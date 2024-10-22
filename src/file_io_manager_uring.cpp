// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#include "file_io_manager_uring.h"

#include <cassert>
#include <cstdio>
#include <iostream>
#include "tsl/robin_map.h"
#include "utils.h"
#include "timer.h"
#define MAX_EVENTS 1024

namespace {
  typedef struct io_uring io_uring_t;
  typedef struct iovec iovec_t;
  typedef struct io_uring_sqe io_uring_sqe_t;
  typedef struct io_uring_cqe io_uring_cqe_t;
}  // namespace

FileIOManagerUring::~FileIOManagerUring() {
  for (auto fd : this->fds) {
    int64_t ret;
    // check to make sure file_desc is closed
    ret = ::fcntl(fd, F_GETFD);
    if (ret == -1) {
      if (errno != EBADF) {
        std::cerr << "close() not called" << std::endl;
        // close file desc
        ret = ::close(fd);
        // error checks
        if (ret == -1) {
          std::cerr << "close() failed; returned " << ret << ", errno=" << errno
                    << ":" << ::strerror(errno) << std::endl;
        }
      }
    }
  }
}

io_uring_t& FileIOManagerUring::get_ring() {
  std::unique_lock<std::mutex> lk(ring_mut);
  // perform checks only in DEBUG mode
  if (ring_map.find(std::this_thread::get_id()) == ring_map.end()) {
    std::cerr << "bad thread access; returning -1 as io_context_t" << std::endl;
    exit(-1);
  } else {
    return ring_map[std::this_thread::get_id()];
  }
}

void FileIOManagerUring::register_thread() {
  auto                         my_id = std::this_thread::get_id();
  std::unique_lock<std::mutex> lk(ring_mut);
  if (ring_map.find(my_id) != ring_map.end()) {
    std::cerr << "multiple calls to register_thread from the same thread"
              << std::endl;
    return;
  }
  io_uring_t ring;
  int ret = io_uring_queue_init(MAX_EVENTS, &ring, 0);
  if (ret != 0) {
    lk.unlock();
    assert(errno != EAGAIN);
    assert(errno != ENOMEM);
    std::cerr << "io_setup() failed; returned " << ret << ", errno=" << errno
              << ":" << ::strerror(errno) << std::endl;
  } else {
    diskann::cout << "allocating ring to thread-id:" << my_id
                  << std::endl;
    ring_map[my_id] = ring;
  }
  lk.unlock();
}

void FileIOManagerUring::deregister_thread() {
  auto                         my_id = std::this_thread::get_id();
  std::unique_lock<std::mutex> lk(ring_mut);
  assert(ring_map.find(my_id) != ring_map.end());

  lk.unlock();
  io_uring_t ring = this->get_ring();
	io_uring_queue_exit(&ring);
  //  assert(ret == 0);
  lk.lock();
  ring_map.erase(my_id);
  std::cerr << "returned ring from thread-id:" << my_id << std::endl;
  lk.unlock();
}

void FileIOManagerUring::deregister_all_threads() {
  std::unique_lock<std::mutex> lk(ring_mut);
  for (auto x = ring_map.begin(); x != ring_map.end(); x++) {
    io_uring_t ring = x.value();
  	io_uring_queue_exit(&ring);
  }
  ring_map.clear();
}

int FileIOManagerUring::open(const std::string &fname, const int flags) {
  int file_desc;
  if (O_CREAT & flags) {
    file_desc = ::open(fname.c_str(), flags, S_IRUSR | S_IWUSR);
  } else {
    file_desc = ::open(fname.c_str(), flags);
  }
  // error checks
  assert(file_desc != -1);
  if ( file_desc == -1) {
    std::cerr << "Opened file : " << fname << std::endl;
  }
  this->fds.push_back(file_desc);
  return this->fds.size() - 1;
}

void FileIOManagerUring::close() {
  for (auto fd : this->fds) {
    // check to make sure file_desc is closed
    ::fcntl(fd, F_GETFD);

    ::close(fd);
  }
}

void FileIOManagerUring::read(std::vector<AlignedRead> &read_reqs,
                              io_uring_t& ring, int fid) {
  // assume all read from the same place
  assert(this->fds[fid] != -1);
  std::vector<int> fids;
  fids.push_back(fid);
  auto n_ops = submit_read_reqs(read_reqs, fids, ring);
  get_events(ring, n_ops);
}



int FileIOManagerUring::submit_read_reqs(std::vector<AlignedRead> &read_reqs,
                                         std::vector<int> &fids,
                                         io_uring_t& ring) {
  if (read_reqs.size() > MAX_EVENTS) {
    std::cerr << "The number of requests should not exceed " << MAX_EVENTS << std::endl;
    exit(-1);
  }
  int n_ops = read_reqs.size();
  std::vector<iovec_t> iovecs(n_ops);
  for (int j = 0; j < n_ops; j++) {
    iovecs[j].iov_base = read_reqs[j].buf;
		iovecs[j].iov_len = read_reqs[j].len;
	  io_uring_sqe_t* sqe = io_uring_get_sqe(&ring);
		io_uring_prep_readv(sqe, this->fds[fids[j]],
                        &(iovecs[j]), 1, read_reqs[j].offset);
    io_uring_sqe_set_data(sqe, (void*) iovecs[j].iov_base);

    int ret = io_uring_submit(&ring);
    if (ret < 0) {
      std::cerr << "io_uring_submit() failed;" << std::endl;
      exit(-1);
    }
  }

  return n_ops;
}

void FileIOManagerUring::get_events(io_uring_t& ring, int n_ops) {
	io_uring_cqe_t *cqe;
	for (int i = 0; i < n_ops; i++) {
    auto ret = io_uring_wait_cqe(&ring, &cqe);
    if (ret < 0 || cqe->res < 0) {
      std::cerr << "io_getevents() failed; returned " << ret << std::endl;
      exit(-1);
    }
    char* sector_buf = (char*) io_uring_cqe_get_data(cqe);
		io_uring_cqe_seen(&ring, cqe);
  }
}

int FileIOManagerUring::get_events(io_uring_t& ring, int min_r, int max_r, std::vector<char*>& ofts) {
  struct io_uring_cqe *cqe;
  unsigned head;
  unsigned i = 0;

  if (min_r != 0) {
    auto ret = io_uring_wait_cqe_nr(&ring, &cqe, min_r);
    if (ret < 0) {
      std::cerr << "io_uring_wait_cqe_nr() failed; returned " << ret << std::endl;
      exit(-1);
    }
  }

  io_uring_for_each_cqe(&ring, head, cqe) {
    ofts[i] = (char*) io_uring_cqe_get_data(cqe);
    i++;
  }
  io_uring_cq_advance(&ring, i);

  return i;
}


void FileIOManagerUring::submit_read_req(AlignedRead* read_req, int fid, io_uring_t& ring, void* data) {
  iovec_t iovec;
  iovec.iov_base = read_req->buf;
  iovec.iov_len = read_req->len;

	io_uring_sqe_t* sqe = io_uring_get_sqe(&ring);
  io_uring_prep_readv(sqe, this->fds[fid], &iovec, 1, read_req->offset);
  io_uring_sqe_set_data(sqe, data);

  int ret = io_uring_submit(&ring);
  if (ret < 0) {
    std::cerr << "io_uring_submit() failed;" << std::endl;
    exit(-1);
  }
}

void* FileIOManagerUring::get_event(struct io_uring& ring) {
	io_uring_cqe_t *cqe;
  auto ret = io_uring_wait_cqe(&ring, &cqe);
  if (ret < 0 || cqe->res < 0) {
    std::cerr << "io_getevents() failed; returned " << ret << ", cqe res: " << cqe->res << std::endl;
    exit(-1);
  }
  void* data = io_uring_cqe_get_data(cqe);
  io_uring_cqe_seen(&ring, cqe);

  return data;
}
