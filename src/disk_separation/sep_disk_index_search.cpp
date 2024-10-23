#include <immintrin.h>
#include <cstdlib>
#include <cstring>
#include "logger.h"
#include "percentile_stats.h"
#include "sep_disk_index.h"
#include "timer.h"

namespace diskann {
  // data could be parse streamingly from queue.
  template<typename T>
  void SepDiskIndex<T>::page_search(
      const T *query_ptr, const _u64 query_num, const _u64 query_aligned_dim, const _u64 k_search, const _u32 mem_L,
      const _u64 l_search, std::vector<_u64>& indices_vec, std::vector<float>& distances_vec,
      const _u64 beam_width, const _u32 io_limit, const bool use_reorder_data,
      const float pq_filter_ratio, QueryStats* stats_ptr) {
    // here are global checks / global data init.
    if (beam_width > MAX_N_SECTOR_READS)
      throw ANNException("Beamwidth can not be higher than MAX_N_SECTOR_READS",
                         -1, __FUNCSIG__, __FILE__, __LINE__);

    uint32_t query_dim = metric == diskann::Metric::INNER_PRODUCT ? this-> data_dim - 1: this-> data_dim;

    // atomic pointer to query.
    std::atomic_int cur_task = 0;
    // parallel for
    pool->runTask([&, this](int tid) {
      // thread local data init
      struct io_uring& ring = rings[tid];
      auto scratch = scratchs[tid];
      auto query_scratch = &(scratchs[tid]);
      // these pointers can init earlier
      const T *    query = scratch.aligned_query_T;
      const float *query_float = scratch.aligned_query_float;
      // sector scratch
      _u64 &sector_scratch_idx = query_scratch->sector_idx;
      char *sector_scratch = query_scratch->sector_scratch;
      float *pq_dists = query_scratch->aligned_pqtable_dist_scratch;
      // query <-> neighbor list
      float *dist_scratch = query_scratch->aligned_dist_scratch;
      _u8 *  pq_coord_scratch = query_scratch->aligned_pq_coord_scratch;
      // visited map/set
      tsl::robin_set<_u32> &page_visited = *(query_scratch->page_visited);
      tsl::robin_set<_u32> &visited = *(query_scratch->visited);

      // pre-allocated data field for searching
      std::vector<std::pair<_u32, const char*>> vis_cand; 
      vis_cand.reserve(20);   // at most researve 12 is enough
      // pre-allocated buffer, will clear up each iter/step.
      std::vector<char*> tmp_bufs(MAX_N_SECTOR_READS);
      std::vector<int> read_fids(MAX_N_SECTOR_READS);
      std::vector<AlignedRead> frontier_read_reqs(MAX_N_SECTOR_READS);
      std::vector<unsigned> nbr_buf(max_degree);
      // record the frontier node, also used to record search path.
      std::vector<FrontierNode> frontier(MAX_N_SECTOR_READS * 2);

      unsigned graph_header_offset = sizeof(unsigned) * (1 + this->nnodes_per_sector);
      unsigned emb_header_offset = sizeof(unsigned) * (1 + this->n_embs_per_sector);
      if (!GRAPH_LAYOUT_IN_DISK) {
        graph_header_offset = 0;
      }
      if (!EMB_LAYOUT_IN_DISK) {
        emb_header_offset = 0;
      }

      while(true) {
        size_t task_id = cur_task++;
        if (task_id >= query_num) {
          break;
        }
        Timer query_timer, tmp_timer, part_timer;

        // get the current query pointers
        const T* query1 = query_ptr + (task_id * query_aligned_dim);
        _u64* indices = indices_vec.data() + (task_id * k_search);
        float* distances = distances_vec.data() + (task_id * k_search);
        QueryStats* stats = stats_ptr + task_id;

        _mm_prefetch((char *) query1, _MM_HINT_T1);
        // copy query to thread specific aligned and allocated memory (for distance
        // calculations we need aligned data)
        float query_norm = 0;
        for (_u32 i = 0; i < query_dim; i++) {
          scratch.aligned_query_float[i] = query1[i];
          scratch.aligned_query_T[i] = query1[i];
          query_norm += query1[i] * query1[i];
        }
        // if inner product, we also normalize the query and set the last coordinate
        // to 0 (this is the extra coordindate used to convert MIPS to L2 search)
        if (metric == diskann::Metric::INNER_PRODUCT) {
          query_norm = std::sqrt(query_norm);
          scratch.aligned_query_T[this->data_dim - 1] = 0;
          scratch.aligned_query_float[this->data_dim - 1] = 0;
          for (_u32 i = 0; i < this->data_dim - 1; i++) {
            scratch.aligned_query_T[i] /= query_norm;
            scratch.aligned_query_float[i] /= query_norm;
          }
        }
        // reset query
        query_scratch->reset();

        // query <-> PQ chunk centers distances
        pq_table.populate_chunk_distances(query_float, pq_dists);

        std::vector<Neighbor> retset(l_search + 1);
        unsigned cur_list_size = 0;

        std::vector<Neighbor> full_retset;
        full_retset.reserve(4096);

        // lambda to batch compute query<-> node distances in PQ space
        auto compute_pq_dists = [this, pq_coord_scratch, pq_dists](const unsigned *ids,
                                                                const _u64 n_ids,
                                                                float *dists_out) {
          pq_flash_index_utils::aggregate_coords(ids, n_ids, this->data, this->n_chunks,
                            pq_coord_scratch);
          pq_flash_index_utils::pq_dist_lookup(pq_coord_scratch, n_ids, this->n_chunks, pq_dists,
                          dists_out);
        };

        auto compute_exact_dists_and_push = [&](const char* node_buf, const unsigned id) -> float {
          float cur_expanded_dist = dist_cmp->compare(query, (T*)node_buf,
                                                (unsigned) aligned_dim);
          if (stats != nullptr) {
            stats->n_ext_cmps++;
          }
          full_retset.push_back(Neighbor(id, cur_expanded_dist, true));
          return cur_expanded_dist;
        };

        
        auto add_to_retset = [&](const int nbor_id, const float nbor_dist, const bool flag, unsigned& nk) {
          if (nbor_dist >= retset[cur_list_size - 1].distance && (cur_list_size == l_search)) {
            return;
          }
          Neighbor nn(nbor_id, nbor_dist, flag);
          // Return position in sorted list where nn inserted
          auto r = InsertIntoPool(retset.data(), cur_list_size, nn);
          if (cur_list_size < l_search) ++cur_list_size;
          if (r < nk) nk = r;
        };

        auto compute_and_push_nbrs = [&](const char *node_buf, unsigned& nk) {
          unsigned *node_nbrs = (unsigned*) node_buf;
          unsigned nnbrs = *(node_nbrs++);
          unsigned nbors_cand_size = 0;
          if (nnbrs > max_degree) {
            std::cerr << "error nnbrs: " << nnbrs << std::endl;
            exit(-1);
          }
          for (unsigned m = 0; m < nnbrs; ++m) {
            if (visited.find(node_nbrs[m]) != visited.end()) {
              continue;
            }
            else {
              visited.insert(node_nbrs[m]);
              nbr_buf[nbors_cand_size++] = node_nbrs[m];
            }
          }
          if (stats != nullptr) {
            stats->insert_visited += nbors_cand_size;
            stats->check_visited += nnbrs;
          }
          if (nbors_cand_size) {
            _mm_prefetch((char *) nbr_buf.data(), _MM_HINT_T1);
            compute_pq_dists(nbr_buf.data(), nbors_cand_size, dist_scratch);
            if (stats != nullptr) {
              stats->n_cmps += (double) nbors_cand_size;
            }
            for (unsigned m = 0; m < nbors_cand_size; ++m) {
              const int nbor_id = nbr_buf[m];
              const float nbor_dist = dist_scratch[m];
              add_to_retset(nbor_id, nbor_dist, true, nk);
            }
          }
        };

        auto compute_and_add_to_retset = [&](const unsigned *node_ids, const _u64 n_ids) {
          compute_pq_dists(node_ids, n_ids, dist_scratch);
          for (_u64 i = 0; i < n_ids; ++i) {
            retset[cur_list_size].id = node_ids[i];
            retset[cur_list_size].distance = dist_scratch[i];
            retset[cur_list_size++].flag = true;
            visited.insert(node_ids[i]);
          }
        };

        part_timer.reset();
        if (mem_L) {
          std::vector<unsigned> mem_tags(mem_L);
          std::vector<float> mem_dists(mem_L);
          std::vector<T*> res = std::vector<T*>();
          mem_index_->search_with_tags(query, mem_L, mem_L, mem_tags.data(), mem_dists.data(), nullptr, res);
          compute_and_add_to_retset(mem_tags.data(), std::min((unsigned)mem_L, (unsigned)l_search));
        } else {
          _u32   best_medoid = 0;
          float  best_dist = (std::numeric_limits<float>::max)();
          for (_u64 cur_m = 0; cur_m < num_medoids; cur_m++) {
            float cur_expanded_dist = dist_cmp_float->compare(
                query_float, centroid_data + aligned_dim * cur_m,
                (unsigned) aligned_dim);
            if (cur_expanded_dist < best_dist) {
              best_medoid = medoids[cur_m];
              best_dist = cur_expanded_dist;
            }
          }
          compute_and_add_to_retset(&best_medoid, 1);
        }

        std::sort(retset.begin(), retset.begin() + cur_list_size);

        if (stats != nullptr) {
          stats->preprocess_us += (double) part_timer.elapsed();
        }
        unsigned num_ios = 0;

        _u32 queuing_task = 0;
        _u32 dispatch_threhold_max = beam_width * 2;
        _u32 dispatch_threhold_min = beam_width * 2 - 1;
        _u32 nk = 0;  // all fn in retset before this fn are marked.
        while (num_ios < io_limit) {

          if (queuing_task > 0) {
            part_timer.reset();

            void* void_fn_ptr = io_manager->get_event(ring);
            FrontierNode* fn_ptr = (FrontierNode*) void_fn_ptr;
            const _u32 exact_id = fn_ptr->id;
            const _u32 pid = fn_ptr->pid;
            char* sector_buf = fn_ptr->sector_buf;

            if (stats != nullptr) stats->read_disk_us += (double) part_timer.elapsed();
            part_timer.reset();

            unsigned p_size;
            unsigned* p_layout;
            if (!GRAPH_LAYOUT_IN_DISK) {
              p_size = gp_layout_[pid].size();
              p_layout = gp_layout_[pid].data();
            } else {
              p_layout = (unsigned*) sector_buf;
              p_size = *(p_layout++);
            }
            // note that here may involve repeated computation.
            compute_pq_dists(p_layout, p_size, dist_scratch);

            if (stats != nullptr) stats->n_cmps += p_size;

            unsigned cand_size = 0;
            for (unsigned j = 0; j < p_size; ++j) {
              unsigned id = p_layout[j];
              if (id != exact_id && dist_scratch[j] >= retset[cur_list_size - 1].distance * pq_filter_ratio) {
                continue;
              }

              if (visited.find(id) == visited.end()) {
                visited.insert(id);
                add_to_retset(id, dist_scratch[j], false, nk);
              }

              char *node_buf = sector_buf + graph_header_offset + j * graph_node_len;
              _mm_prefetch((char *) node_buf, _MM_HINT_T0);
              vis_cand[cand_size++] = std::make_pair(id, node_buf);
            }
            for (unsigned j = 0; j < cand_size; ++j) {
              compute_and_push_nbrs(vis_cand[j].second, nk);
            }
            if (stats != nullptr) stats->disk_proc_us += (double) part_timer.elapsed();

            queuing_task--;
          }

          if (queuing_task < dispatch_threhold_min) {

            double io_submit_time = 0;
            part_timer.reset();
            // clear iteration state
            _u32 marker = nk;
            _u32 num_append = 0;
            // distribute read nodes
            while (marker < cur_list_size && num_append + queuing_task < dispatch_threhold_max) {
              if (retset[marker].flag) {
                auto pid = id2page_[retset[marker].id];
                if (page_visited.find(pid) == page_visited.end()) {
                  page_visited.insert(pid);
                  num_append++;

                  auto sector_buf = sector_scratch + sector_scratch_idx * SECTOR_LEN;
                  sector_scratch_idx = (sector_scratch_idx + 1) % MAX_N_SECTOR_READS;
                  auto offset = (static_cast<_u64>(pid + 1)) * SECTOR_LEN;  // one page for metadata
                  auto aligned_read = AlignedRead(offset, SECTOR_LEN, sector_buf);
                  frontier.emplace_back(retset[marker].id, pid, graph_fid, sector_buf);
                  FrontierNode* fn_ptr = &(frontier[frontier.size() - 1]);

                  tmp_timer.reset();
                  io_manager->submit_read_req(&aligned_read, graph_fid, ring, (void*)fn_ptr);
                  io_submit_time += (double) tmp_timer.elapsed();

                  if (stats != nullptr) {
                    stats->n_4k++;
                    stats->n_ios++;
                  }
                  num_ios++;
                }
                retset[marker].flag = false;
              }
              marker++;
            }
            if (stats != nullptr) {
              stats->read_disk_us += io_submit_time;
              stats->dispatch_us += (double) part_timer.elapsed() - io_submit_time;
            }
            nk = marker;

            queuing_task += num_append;
            if (num_append == 0 && queuing_task == 0) break;
          }
        }
        part_timer.reset();

        // deperated here!
        frontier.clear();

        // done traversal, start read exact embedding.
        frontier_read_reqs.clear();
        read_fids.clear();
        page_visited.clear(); // here use page_visited for emb layout.
        tsl::robin_map<char*, unsigned> sec_buf2pid;
        for (_u32 i = 0; i < cur_list_size; i++) {
          auto pid = id2emb_page_[retset[i].id];
          if (page_visited.find(pid) == page_visited.end()) {
            auto sector_buf = sector_scratch + sector_scratch_idx * SECTOR_LEN;
            sector_scratch_idx = (sector_scratch_idx + 1) % MAX_N_SECTOR_READS;
            auto offset = (static_cast<_u64>(pid)) * SECTOR_LEN;
            offset += SECTOR_LEN; // one page for metadata
            frontier_read_reqs.push_back(AlignedRead(offset, SECTOR_LEN, sector_buf));
            read_fids.push_back(emb_fid);
            page_visited.insert(pid);
            sec_buf2pid.insert({sector_buf, pid});
          }
        }
        auto n_ops = io_manager->submit_read_reqs(frontier_read_reqs, read_fids, ring);
        if (stats != nullptr) {
          stats-> n_emb_ios = n_ops;
        }
        while (n_ops > 0) {
          int n_read_blks = io_manager->get_events(ring, 1, n_ops, tmp_bufs);
          n_ops -= n_read_blks;
          for (int i = 0; i < n_read_blks; i++) {
            auto sector_buf = tmp_bufs[i];
            auto pid = sec_buf2pid[sector_buf];
            bool found = false;
            if (EMB_LAYOUT_IN_DISK) {
              unsigned *node_nbrs = (unsigned*) sector_buf;
              unsigned nnbrs = *(node_nbrs++);
              for (_u64 j = 0; j < nnbrs; j++) {
                if (visited.find(node_nbrs[j]) != visited.end()) {
                  found = true;
                  char *node_buf = sector_buf + emb_header_offset + j * emb_node_len;
                  _mm_prefetch((char *) node_buf, _MM_HINT_T0);
                  compute_exact_dists_and_push(node_buf, node_nbrs[j]);
                }
              }
            } else {
              for (_u64 j = 0; j < emb_layout_[pid].size(); j++) {
                if (visited.find(emb_layout_[pid][j]) != visited.end()) {
                  found = true;
                  char *node_buf = sector_buf + emb_header_offset + j * emb_node_len;
                  _mm_prefetch((char *) node_buf, _MM_HINT_T0);
                  compute_exact_dists_and_push(node_buf, emb_layout_[pid][j]);
                }
              }
            }
            if (!found) {
              // check correctness.
              std::cerr << "error: node not found in page " << pid << std::endl;
              exit(-1);
            }
          }
        }

        // clear the data.
        frontier_read_reqs.clear();
        read_fids.clear();
        visited.clear();
        page_visited.clear();
        sec_buf2pid.clear();

        // re-sort by distance
        std::sort(full_retset.begin(), full_retset.end(),
                  [](const Neighbor &left, const Neighbor &right) {
                    return left.distance < right.distance;
                  });

        // copy k_search values
        _u64 t = 0;
        for (_u64 i = 0; i < full_retset.size() && t < k_search; i++) {
          if (i > 0 && full_retset[i].id == full_retset[i - 1].id) {
            continue;
          }
          indices[t] = full_retset[i].id;
          if (distances != nullptr) {
            distances[t] = full_retset[i].distance;
            if (metric == diskann::Metric::INNER_PRODUCT) {
              // flip the sign to convert min to max
              distances[t] = (-distances[t]);
              // rescale to revert back to original norms (cancelling the effect of
              // base and query pre-processing)
              if (max_base_norm != 0)
                distances[t] *= (max_base_norm * query_norm);
            }
          }
          t++;
        }

        if (t < k_search) {
          diskann::cerr << "The number of unique ids is less than topk" << std::endl;
          exit(1);
        }

        if (stats != nullptr) {
          stats->total_us = (double) query_timer.elapsed();
          stats->postprocess_us = (double) part_timer.elapsed();
        }
      }
    });
  }

  template class SepDiskIndex<_u8>;
  template class SepDiskIndex<_s8>;
  template class SepDiskIndex<float>;
} // namespace diskann
