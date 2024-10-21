// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "logger.h"
#include "sep_disk_index.h"
#include <malloc.h>
#include "percentile_stats.h"

#include <omp.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <thread>
#include "distance.h"
#include "exceptions.h"
#include "parameters.h"
#include "pq_flash_index_utils.h"
#include "timer.h"
#include "utils.h"

#include "cosine_similarity.h"
#include "tsl/robin_set.h"

#define GRAPH_ONLY 1
#define EMB_ONLY 2

namespace diskann {
  template<typename T>
  SepDiskIndex<T>::SepDiskIndex(std::shared_ptr<FileIOManagerUring> &IOManager,
                                diskann::Metric m)
      : io_manager(IOManager), metric(m) {
    if (m == diskann::Metric::COSINE || m == diskann::Metric::INNER_PRODUCT) {
      if (std::is_floating_point<T>::value) {
        diskann::cout << "Cosine metric chosen for (normalized) float data."
                         "Changing distance to L2 to boost accuracy."
                      << std::endl;
        m = diskann::Metric::L2;
      } else {
        diskann::cerr << "WARNING: Cannot normalize integral data types."
                      << " This may result in erroneous results or poor recall."
                      << " Consider using L2 distance with integral data types."
                      << std::endl;
      }
    }

    this->dist_cmp.reset(diskann::get_distance_function<T>(m));
    this->dist_cmp_float.reset(diskann::get_distance_function<float>(m));
  }

  template<typename T>
  SepDiskIndex<T>::~SepDiskIndex() {
    if (data != nullptr) {
      delete[] data;
    }

    if (centroid_data != nullptr)
      aligned_free(centroid_data);
    // delete backing bufs for nhood and coord cache
    if (nhood_cache_buf != nullptr) {
      delete[] nhood_cache_buf;
      diskann::aligned_free(coord_cache_buf);
    }

    if (load_flag) {
      this->destroy_thread_data();
      io_manager->close();
    }

    mem_index_.reset();
  }


  template<typename T>
  void SepDiskIndex<T>::setup_thread_data(_u64 nthreads) {
    pool = std::make_shared<ThreadPool>(nthreads);
    rings.resize(nthreads);
    scratchs.resize(nthreads);
    // parallel for
    pool->runTask([&, this](int tid) {
      this->io_manager->register_thread();
      rings[tid] = this->io_manager->get_ring();
      // alloc space for the thread
      DataScratch<T> scratch;
      diskann::alloc_aligned((void **) &scratch.sector_scratch,
                              (_u64) MAX_N_SECTOR_READS * (_u64) SECTOR_LEN,
                              SECTOR_LEN);
      diskann::alloc_aligned(
          (void **) &scratch.aligned_pq_coord_scratch,
          (_u64) MAX_GRAPH_DEGREE * (_u64) MAX_PQ_CHUNKS * sizeof(_u8), 256);
      diskann::alloc_aligned((void **) &scratch.aligned_pqtable_dist_scratch,
                              256 * (_u64) MAX_PQ_CHUNKS * sizeof(float), 256);
      diskann::alloc_aligned((void **) &scratch.aligned_dist_scratch,
                              (_u64) MAX_GRAPH_DEGREE * sizeof(float), 256);
      diskann::alloc_aligned((void **) &scratch.aligned_query_T,
                              this->aligned_dim * sizeof(T), 8 * sizeof(T));
      diskann::alloc_aligned((void **) &scratch.aligned_query_float,
                              this->aligned_dim * sizeof(float),
                              8 * sizeof(float));
      scratch.visited = new tsl::robin_set<_u32>(4096);
      scratch.page_visited = new tsl::robin_set<_u32>(1024);
      scratch.exact_visited = new tsl::robin_map<_u32, bool>(1024);

      memset(scratch.aligned_query_T, 0, this->aligned_dim * sizeof(T));
      memset(scratch.aligned_query_float, 0,
              this->aligned_dim * sizeof(float));
      scratchs[tid] = scratch;
    });
    load_flag = true;
  }

  template<typename T>
  void SepDiskIndex<T>::destroy_thread_data() {
    diskann::cout << "Clearing scratch" << std::endl;
    assert(this->scratchs.size() == this->max_nthreads);
    for (_u64 tid = 0; tid < this->max_nthreads; tid++) {
      auto &scratch = scratchs[tid];
      diskann::aligned_free((void *) scratch.sector_scratch);
      diskann::aligned_free((void *) scratch.aligned_pq_coord_scratch);
      diskann::aligned_free((void *) scratch.aligned_pqtable_dist_scratch);
      diskann::aligned_free((void *) scratch.aligned_dist_scratch);
      diskann::aligned_free((void *) scratch.aligned_query_float);
      diskann::aligned_free((void *) scratch.aligned_query_T);

      delete scratch.visited;
      delete scratch.page_visited;
    }
    this->io_manager->deregister_all_threads();
  }

  template<typename T>
  void SepDiskIndex<T>::use_medoids_data_as_centroids() {
    if (centroid_data != nullptr)
      aligned_free(centroid_data);
    alloc_aligned(((void **) &centroid_data),
                  num_medoids * aligned_dim * sizeof(float), 32);
    std::memset(centroid_data, 0, num_medoids * aligned_dim * sizeof(float));

    struct io_uring &ring = rings[0];
    diskann::cout << "Loading centroid data from medoids vector data of "
                  << num_medoids << " medoid(s)" << std::endl;
    for (uint64_t cur_m = 0; cur_m < num_medoids; cur_m++) {
      auto medoid = medoids[cur_m];
      // read medoid nhood
      char *medoid_buf = nullptr;
      alloc_aligned((void **) &medoid_buf, SECTOR_LEN, SECTOR_LEN);
      std::vector<AlignedRead> medoid_read(1);
      medoid_read[0].len = SECTOR_LEN;
      medoid_read[0].buf = medoid_buf;
      medoid_read[0].offset = NODE_SECTOR_NO(medoid) * SECTOR_LEN;
      io_manager->read(medoid_read, ring);

      // all data about medoid
      char *medoid_node_buf = OFFSET_TO_NODE(medoid_buf, medoid);

      // add medoid coords to `coord_cache`
      T *medoid_coords = new T[data_dim];
      T *medoid_disk_coords = OFFSET_TO_NODE_COORDS(medoid_node_buf);
      memcpy(medoid_coords, medoid_disk_coords, disk_bytes_per_point);

      if (!use_disk_index_pq) {
        for (uint32_t i = 0; i < data_dim; i++)
          centroid_data[cur_m * aligned_dim + i] = medoid_coords[i];
      } else {
        disk_pq_table.inflate_vector((_u8 *) medoid_coords,
                                     (centroid_data + cur_m * aligned_dim));
      }

      aligned_free(medoid_buf);
      delete[] medoid_coords;
    }
  }

  template<typename T>
  void SepDiskIndex<T>::load_mem_index(Metric metric, const size_t query_dim, 
      const std::string& mem_index_path, const _u32 num_threads,
      const _u32 mem_L) {
      if (mem_index_path.empty()) {
        diskann::cerr << "mem_index_path is needed" << std::endl;
        exit(1);
      }
      mem_index_ = std::make_unique<diskann::Index<T, uint32_t>>(metric, query_dim, 0, false, true);
      mem_index_->load(mem_index_path.c_str(), num_threads, mem_L);
  }

  template<typename T>
  int SepDiskIndex<T>::load(uint32_t num_threads, const char *index_prefix,
                           const std::string& disk_graph_prefix, const std::string& disk_emb_prefix) {
    std::string pq_table_bin = std::string(index_prefix) + "_pq_pivots.bin";
    std::string pq_compressed_vectors =
        std::string(index_prefix) + "_pq_compressed.bin";
    std::string disk_index_file = std::string(index_prefix) + "_disk.index";
    std::string disk_graph_file = disk_graph_prefix + "_disk_graph.index";
    std::string disk_emb_file = disk_emb_prefix + "_disk_emb.index";

    size_t pq_file_dim, pq_file_num_centroids;
    get_bin_metadata(pq_table_bin, pq_file_num_centroids, pq_file_dim,
                     METADATA_SIZE);

    this->disk_graph_file = disk_graph_file;
    this->disk_emb_file = disk_emb_file;

    if (pq_file_num_centroids != 256) {
      diskann::cout << "Error. Number of PQ centroids is not 256. Exitting."
                    << std::endl;
      return -1;
    }

    this->data_dim = pq_file_dim;
    // will reset later if we use PQ on disk
    this->disk_data_dim = this->data_dim;
    // will change later if we use PQ on disk or if we are using
    // inner product without PQ
    this->disk_bytes_per_point = this->data_dim * sizeof(T);
    this->aligned_dim = ROUND_UP(pq_file_dim, 8);

    size_t npts_u64, nchunks_u64;
    diskann::load_bin<_u8>(pq_compressed_vectors, this->data, npts_u64,
                           nchunks_u64);

    this->num_points = npts_u64;
    this->n_chunks = nchunks_u64;

    pq_table.load_pq_centroid_bin(pq_table_bin.c_str(), nchunks_u64);

    diskann::cout
        << "Loaded PQ centroids and in-memory compressed vectors. #points: "
        << num_points << " #dim: " << data_dim
        << " #aligned_dim: " << aligned_dim << " #chunks: " << n_chunks
        << std::endl;

    if (n_chunks > MAX_PQ_CHUNKS) {
      std::stringstream stream;
      stream << "Error loading index. Ensure that max PQ bytes for in-memory "
                "PQ data does not exceed "
             << MAX_PQ_CHUNKS << std::endl;
      throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__,
                                  __LINE__);
    }

    // assume disk pq not use. Deleted all codes.

    // read index metadata
    std::ifstream index_metadata(disk_graph_file, std::ios::binary);
    _u32 nr, nc;  // metadata itself is stored as bin format (nr is number of
                  // metadata, nc should be 1)
    READ_U32(index_metadata, nr);
    READ_U32(index_metadata, nc);

    _u64 disk_nnodes;
    _u64 disk_ndims;  // can be disk PQ dim if disk_PQ is set to true
    READ_U64(index_metadata, disk_nnodes);
    READ_U64(index_metadata, disk_ndims);

    std::cout << nr << " " << nc << " " << disk_nnodes << " " << disk_ndims << std::endl;
    if (disk_nnodes != num_points) {
      diskann::cout << "Mismatch in #points for compressed data file and disk "
                       "index file: "
                    << disk_nnodes << " vs " << num_points << std::endl;
      return -1;
    }

    size_t medoid_id_on_file;
    READ_U64(index_metadata, medoid_id_on_file);
    READ_U64(index_metadata, max_node_len);
    READ_U64(index_metadata, nnodes_per_sector);
    max_degree = ((max_node_len - disk_bytes_per_point) / sizeof(unsigned)) - 1;

    this->graph_node_len = max_node_len - disk_bytes_per_point;
    this->emb_node_len = disk_bytes_per_point;

    std::cout << "max node len "<<max_node_len <<" disk bytes "<<disk_bytes_per_point << std::endl;
    if (max_degree > MAX_GRAPH_DEGREE) {
      std::stringstream stream;
      stream << "Error loading index. Ensure that max graph degree (R) does "
                "not exceed "
             << MAX_GRAPH_DEGREE << std::endl;
      throw diskann::ANNException(stream.str(), -1, __FUNCSIG__, __FILE__,
                                  __LINE__);
    }

    // setting up concept of frozen points in disk index for streaming-DiskANN
    READ_U64(index_metadata, this->num_frozen_points);
    _u64 file_frozen_id;
    READ_U64(index_metadata, file_frozen_id);
    if (this->num_frozen_points == 1)
      this->frozen_location = file_frozen_id;
    if (this->num_frozen_points == 1) {
      diskann::cout << " Detected frozen point in index at location "
                    << this->frozen_location
                    << ". Will not output it at search time." << std::endl;
    }

    READ_U64(index_metadata, this->reorder_data_exists);
    if (this->reorder_data_exists) {
      if (this->use_disk_index_pq == false) {
        throw ANNException(
            "Reordering is designed for used with disk PQ compression option",
            -1, __FUNCSIG__, __FILE__, __LINE__);
      }
      READ_U64(index_metadata, this->reorder_data_start_sector);
      READ_U64(index_metadata, this->ndims_reorder_vecs);
      READ_U64(index_metadata, this->nvecs_per_sector);
    }

    diskann::cout << "Disk-Index File Meta-data: ";
    diskann::cout << "# nodes per sector: " << nnodes_per_sector;
    diskann::cout << ", max node len (bytes): " << max_node_len;
    diskann::cout << ", max node degree: " << max_degree << std::endl;

    index_metadata.close();

    // default use page search
    this->load_partition_data(disk_graph_prefix, num_points, GRAPH_ONLY);
    this->load_partition_data(disk_emb_prefix, num_points, EMB_ONLY);

    // open FileIOManager handle to index_file
    std::string graph_fname(disk_graph_file);
    this->graph_fid = io_manager->open(graph_fname, O_DIRECT | O_RDONLY | O_LARGEFILE);
    std::string emb_fname(disk_emb_file);
    this->emb_fid = io_manager->open(emb_fname, O_DIRECT | O_RDONLY | O_LARGEFILE);
    this->max_nthreads = num_threads;
    this->setup_thread_data(num_threads);

    // TODO: assume we don't have medoids file. deperated first.
    num_medoids = 0;
    // num_medoids = 1;
    // medoids = new uint32_t[1];
    // medoids[0] = (_u32)(medoid_id_on_file);
    // use_medoids_data_as_centroids();

    std::string norm_file = std::string(disk_graph_file) + "_max_base_norm.bin";

    if (file_exists(norm_file) && metric == diskann::Metric::INNER_PRODUCT) {
      _u64   dumr, dumc;
      float *norm_val;
      diskann::load_bin<float>(norm_file, norm_val, dumr, dumc);
      this->max_base_norm = norm_val[0];
      std::cout << "Setting re-scaling factor of base vectors to "
                << this->max_base_norm << std::endl;
      delete[] norm_val;
    }

    diskann::cout << "done.." << std::endl;
    return 0;
  }

  template<typename T>
  void SepDiskIndex<T>::load_partition_data(const std::string &index_prefix,
      const _u64 num_points, int mode) {
    std::string partition_file = index_prefix + "_partition.bin";
    std::ifstream part(partition_file);
    _u64          C, partition_nums, nd;
    part.read((char *) &C, sizeof(_u64));
    part.read((char *) &partition_nums, sizeof(_u64));
    part.read((char *) &nd, sizeof(_u64));
    std::cout << partition_file << std::endl;
    diskann::cout << "Partition meta: C: " << C << " partition_nums: " << partition_nums
              << " nd: " << nd << std::endl;
    if (num_points && (nd != num_points)) {
      diskann::cerr << "partition information not correct." << std::endl;
      exit(-1);
    }
    if (mode == GRAPH_ONLY) {
      this->nnodes_per_sector = C;
      if (!GRAPH_LAYOUT_IN_DISK) {
        this->gp_layout_.resize(partition_nums);
      }
      for (unsigned i = 0; i < partition_nums; i++) {
        unsigned s;
        part.read((char *) &s, sizeof(unsigned));
        if (GRAPH_LAYOUT_IN_DISK) {
          // don't load to memory
          std::vector<unsigned> tmp_layout;
          tmp_layout.resize(s);
          part.read((char *) tmp_layout.data(), sizeof(unsigned) * s);

        } else {
          this->gp_layout_[i].resize(s);
          part.read((char *) gp_layout_[i].data(), sizeof(unsigned) * s);
        }
      }
      this->id2page_.resize(nd);
      part.read((char *) id2page_.data(), sizeof(unsigned) * nd);
    } else if (mode == EMB_ONLY) {
      this->n_embs_per_sector = C;
      if (!EMB_LAYOUT_IN_DISK) {
        this->emb_layout_.resize(partition_nums);
      }
      for (unsigned i = 0; i < partition_nums; i++) {
        unsigned s;
        part.read((char *) &s, sizeof(unsigned));
        if (GRAPH_LAYOUT_IN_DISK) {
          // don't load to memory
          std::vector<unsigned> tmp_layout;
          tmp_layout.resize(s);
          part.read((char *) tmp_layout.data(), sizeof(unsigned) * s);

        } else {
          this->emb_layout_[i].resize(s);
          part.read((char *) emb_layout_[i].data(), sizeof(unsigned) * s);
        }
      }
      this->id2emb_page_.resize(nd);
      part.read((char *) id2emb_page_.data(), sizeof(unsigned) * nd);
    }
    diskann::cout << "Load partition data done." << std::endl;
  }

  // instantiations
  template class SepDiskIndex<_u8>;
  template class SepDiskIndex<_s8>;
  template class SepDiskIndex<float>;

}  // namespace diskann
