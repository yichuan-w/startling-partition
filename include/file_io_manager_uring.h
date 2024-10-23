// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include "liburing.h"
#include "aligned_file_reader.h"

class FileIOManagerUring {
 private:
  std::vector<FileHandle> fds; // file descs

 protected:
  tsl::robin_map<std::thread::id, struct io_uring> ring_map;
  std::mutex                                 ring_mut;

 public:
  struct io_uring& get_ring();
 
  ~FileIOManagerUring();

  // register thread-id for a ring
  void register_thread();
  // de-register thread-id for a ring
  void deregister_thread();
  void deregister_all_threads();

  // Open & close ops
  // Blocking calls, return file id.
  int open(const std::string& fname, const int flags);
  void close();

  // process batch of aligned requests in parallel
  // NOTE :: blocking call
  void read(std::vector<AlignedRead>& read_reqs, struct io_uring& ring,
                    int fid = 0);
  int submit_read_reqs(std::vector<AlignedRead>& read_reqs, 
                          std::vector<int> &fids, struct io_uring& ring);
  void get_events(struct io_uring& ring, int n_ops);
  int get_events(struct io_uring& ring, int min_r, int max_r, std::vector<char*>& ofts);

  // submit data and return data.
  void submit_read_req(AlignedRead* read_req, int fid, struct io_uring& ring, void* data);
  void* get_event(struct io_uring& ring);
};
