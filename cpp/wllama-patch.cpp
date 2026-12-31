// Patches for upstream code, applied at link time with -Wl,--wrap. See "Patches" in README-dev.md

#ifndef _GNU_SOURCE
#define _GNU_SOURCE // fopencookie
#endif

#include <emscripten/emscripten.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../llama.cpp/ggml/src/ggml-backend-impl.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"

#include "wllama-patch.h"
#include "tarkh/moe-cache.hpp"

//
// abort: print the stack trace
//

extern "C" void __real_abort(void);
extern "C" void __wrap_abort(void)
{
  char buf[4096];
  emscripten_get_callstack(EM_LOG_JS_STACK | EM_LOG_NO_PATHS, buf, sizeof(buf));
  for (size_t i = 0; i < sizeof(buf); i++)
  {
    if (buf[i] == '\n')
      buf[i] = '|';
  }
  fprintf(stderr, "@@STACK@@%s\n", buf);
  fflush(stderr);
  __real_abort();
}

//
// ggml threadpool: one shared pool
//

// only one pool for everything (llama, mtmd, graphs with no pool). A second pool needs more workers, and a new worker cannot start while the main thread waits at a barrier
static struct ggml_threadpool *shared_threadpool = nullptr;
static int shared_threadpool_n_threads = 0;
static int shared_threadpool_refs = 0;

extern "C" struct ggml_threadpool *__real_ggml_threadpool_new(struct ggml_threadpool_params *params);
extern "C" struct ggml_threadpool *__wrap_ggml_threadpool_new(struct ggml_threadpool_params *params)
{
  // reuse the pool if it is big enough; a paused pool is a pair with another pool, do not share it
  if (shared_threadpool && !params->paused && params->n_threads <= shared_threadpool_n_threads)
  {
    shared_threadpool_refs++;
    return shared_threadpool;
  }
  struct ggml_threadpool *threadpool = __real_ggml_threadpool_new(params);
  if (!shared_threadpool && threadpool)
  {
    shared_threadpool = threadpool;
    shared_threadpool_n_threads = params->n_threads;
    shared_threadpool_refs = 1;
  }
  return threadpool;
}

extern "C" void __real_ggml_threadpool_free(struct ggml_threadpool *threadpool);
extern "C" void __wrap_ggml_threadpool_free(struct ggml_threadpool *threadpool)
{
  if (threadpool && threadpool == shared_threadpool)
  {
    if (--shared_threadpool_refs > 0)
      return;
    shared_threadpool = nullptr;
    shared_threadpool_n_threads = 0;
  }
  __real_ggml_threadpool_free(threadpool);
}

bool force_single_thread = false;
extern "C" struct ggml_cplan __real_ggml_graph_plan(
    const struct ggml_cgraph *cgraph,
    int n_threads,
    struct ggml_threadpool *threadpool);

extern "C" struct ggml_cplan __wrap_ggml_graph_plan(
    const struct ggml_cgraph *cgraph,
    int n_threads,
    struct ggml_threadpool *threadpool)
{
  return __real_ggml_graph_plan(cgraph, force_single_thread ? 1 : n_threads, threadpool ? threadpool : shared_threadpool);
}

//
// mtmd: record the mtmd context of the server
//

// the mtmd context of the server is private, TTS and realtime need it
mtmd_context *shared_mctx = nullptr;

extern "C" mtmd_context *__real_mtmd_init_from_file(const char *mmproj_fname, const struct llama_model *text_model, const struct mtmd_context_params ctx_params);
extern "C" mtmd_context *__wrap_mtmd_init_from_file(const char *mmproj_fname, const struct llama_model *text_model, const struct mtmd_context_params ctx_params)
{
  shared_mctx = __real_mtmd_init_from_file(mmproj_fname, text_model, ctx_params);
  return shared_mctx;
}

//
// files: there is no emscripten FS. Model files are read from JS, other files are kept in memory. See "File access" in README-dev.md
//

namespace wllama_fs
{
  bool ready = false;
  bool use_async = false;

  void make_sure_ready()
  {
    if (ready)
      return;
    use_async = getenv("USE_ASYNC_FILE") != nullptr;
    ready = true;
  }
}

bool wllama_fs_use_async()
{
  wllama_fs::make_sure_ready();
  return wllama_fs::use_async;
}

// Thin stub - real implementation lives in llama-cpp.js to avoid
// C++ formatter mangling the JS syntax inside EM_ASYNC_JS macros.

// offset, size and out_ptr are passed as double: on wasm32, an i32 above 2GB would arrive in JS as a negative number
EM_ASYNC_JS(size_t, js_file_read_impl, (const char *path_ptr, double offset, double req_size, double out_ptr), {
  return await _wllama_js_file_read(UTF8ToString(Number(path_ptr)), offset, req_size, out_ptr);
});

// without async read (no JSPI, not compat), the worker reads the Blob with FileReaderSync. Returns -1 on error
EM_JS(double, js_file_read_sync_impl, (const char *path_ptr, double offset, double req_size, double out_ptr), {
  return _wllama_js_file_read_sync(UTF8ToString(Number(path_ptr)), offset, req_size, out_ptr);
});

// Read the scales and packed strips of a Qwen4 microbatch in parallel.
EM_ASYNC_JS(int, js_ple_read_impl, (const char *path_ptr, double offsets, int count, double dst, int strip_size), {
  return await _wllama_js_ple_read(UTF8ToString(Number(path_ptr)), offsets, count, dst, strip_size);
});

EM_JS(int, js_gemma4_ple_store, (double model, int chunk, double src, double size), {
  return _wllama_js_gemma4_ple_store(model, chunk, src, size);
});

EM_JS(int, js_gemma4_ple_read, (double model, int chunk, double offset, double dst, double size), {
  return _wllama_js_gemma4_ple_read(model, chunk, offset, dst, size);
});

// -1 if JS does not have this file
EM_JS(double, js_file_size_impl, (const char *path_ptr), {
  return _wllama_js_file_size(UTF8ToString(Number(path_ptr)));
});

static ssize_t js_file_read(const std::string &path, off_t offset, size_t req_size, void *out_ptr)
{
  if (wllama_fs::use_async)
    return (ssize_t)js_file_read_impl(path.c_str(), (double)offset, (double)req_size, (double)(uintptr_t)out_ptr);
  return (ssize_t)js_file_read_sync_impl(path.c_str(), (double)offset, (double)req_size, (double)(uintptr_t)out_ptr);
}

// cookie of the FILE that fopen returns: a model file in JS (data is null), or a file in memory
struct wllama_file
{
  std::string path;
  off_t size = 0; // size of the model file
  std::shared_ptr<std::vector<char>> data;
  off_t pos = 0;
  bool append = false;
  // read-ahead of small reads from JS
  std::vector<char> cache;
  off_t cache_start = 0;

  off_t get_size() const { return data ? (off_t)data->size() : size; }
};

static const size_t JS_CACHE_SIZE = 1024 * 1024;

static std::map<std::string, std::shared_ptr<std::vector<char>>> s_mem_files;

static ssize_t wllama_file_read(void *cookie, char *buf, size_t len)
{
  auto *f = (wllama_file *)cookie;
  // the return value is a ssize_t, fread calls again for the rest
  len = std::min({len, (size_t)1 << 30, (size_t)std::max<off_t>(0, f->get_size() - f->pos)});
  if (len == 0)
    return 0;
  if (f->data)
  {
    memcpy(buf, f->data->data() + f->pos, len);
    f->pos += len;
    return len;
  }

  // large reads (>= 1 MB): write directly into buf, skip the cache
  if (len >= JS_CACHE_SIZE)
  {
    ssize_t n = js_file_read(f->path, f->pos, len, buf);
    if (n > 0)
      f->pos += n;
    return n;
  }

  // small reads: read a full block from JS if the cache does not have them
  if (f->pos < f->cache_start || f->pos + (off_t)len > f->cache_start + (off_t)f->cache.size())
  {
    f->cache.resize(JS_CACHE_SIZE);
    ssize_t n = js_file_read(f->path, f->pos, JS_CACHE_SIZE, f->cache.data());
    f->cache.resize(std::max<ssize_t>(n, 0));
    f->cache_start = f->pos;
    if (n <= 0)
      return n;
    len = std::min(len, (size_t)n);
  }
  memcpy(buf, f->cache.data() + (f->pos - f->cache_start), len);
  f->pos += len;
  return len;
}

static ssize_t wllama_file_write(void *cookie, const char *buf, size_t len)
{
  auto *f = (wllama_file *)cookie;
  if (!f->data)
  {
    errno = EBADF;
    return -1;
  }
  if (f->append)
    f->pos = f->data->size();
  if ((size_t)f->pos + len > f->data->size())
    f->data->resize(f->pos + len);
  memcpy(f->data->data() + f->pos, buf, len);
  f->pos += len;
  return len;
}

static int wllama_file_seek(void *cookie, off_t *offset, int whence)
{
  auto *f = (wllama_file *)cookie;
  off_t base = whence == SEEK_SET ? 0 : whence == SEEK_CUR ? f->pos : f->get_size();
  if (base + *offset < 0)
  {
    errno = EINVAL;
    return -1;
  }
  f->pos = *offset = base + *offset;
  return 0;
}

static int wllama_file_close(void *cookie)
{
  delete (wllama_file *)cookie;
  return 0;
}

extern "C"
{
  FILE *__wrap_fopen(const char *path, const char *mode)
  {
    wllama_fs::make_sure_ready();
    auto f = std::make_unique<wllama_file>();
    f->path = path;
    const bool is_model = strncmp(path, "models/", 7) == 0 || strncmp(path, "/models/", 8) == 0;
    if (is_model)
    {
      // JS has the model files only, they are read-only
      const double size = js_file_size_impl(path);
      if (size < 0 || mode[0] != 'r' || strchr(mode, '+'))
      {
        errno = size < 0 ? ENOENT : EACCES;
        return nullptr;
      }
      f->size = (off_t)size;
    }
    else
    {
      auto it = s_mem_files.find(path);
      if (mode[0] == 'r' && it == s_mem_files.end())
      {
        errno = ENOENT;
        return nullptr;
      }
      if (mode[0] == 'w' || it == s_mem_files.end())
        it = s_mem_files.insert_or_assign(path, std::make_shared<std::vector<char>>()).first;
      f->data = it->second;
      f->append = mode[0] == 'a';
    }

    FILE *fp = fopencookie(f.get(), mode, {wllama_file_read, wllama_file_write, wllama_file_seek, wllama_file_close});
    if (!fp)
      return nullptr;
    f.release();
    // no stdio buffer: reads reach the cookie with their own size, the cookie has its own cache
    if (is_model)
      setvbuf(fp, nullptr, _IONBF, 0);
    return fp;
  }

  int __wrap_remove(const char *path)
  {
    if (s_mem_files.erase(path))
      return 0;
    errno = ENOENT;
    return -1;
  }
}

//
// moe_disk: MoE experts read from the model files on demand
//

EM_JS(int, js_moe_resident_mib, (), {
  return RUN_OPTIONS.moeResidentMiB || 0;
});

EM_JS(int, js_moe_in_ram, (), {
  return RUN_OPTIONS.moeInRam ? 1 : 0;
});

EM_ASYNC_JS(int, js_moe_store, (const char *name, const char *path, double offset, double size), {
  return await _wllama_js_moe_store(UTF8ToString(Number(name)), UTF8ToString(Number(path)), offset, size);
});

EM_JS(int, js_moe_read, (int id, double offset, double dst, double size), {
  return _wllama_js_moe_read(id, offset, dst, size);
});

// data of a tensor in a model file
struct moe_disk_weight
{
  std::string path;
  size_t offs;
  int ram_id = 0;
};

static std::map<std::string, moe_disk_weight> s_moe_disk_weights;

// the buffer holds no memory: the base is a fake address, the experts are only read with get_tensor
static const uintptr_t MOE_DISK_BASE = 0x1000;

static void moe_disk_get_tensor(ggml_backend_buffer_t, const ggml_tensor *tensor, void *data, size_t offset, size_t size)
{
  auto it = s_moe_disk_weights.find(ggml_get_name(tensor));
  if (it == s_moe_disk_weights.end())
    GGML_ABORT("moe_disk: unknown tensor %s", ggml_get_name(tensor));
  if (it->second.ram_id)
  {
    if (!js_moe_read(it->second.ram_id, offset, (uintptr_t)data, size))
      GGML_ABORT("Invalid RAM expert range for %s", ggml_get_name(tensor));
    return;
  }
  size_t done = 0;
  while (done < size)
  {
    ssize_t n = js_file_read(it->second.path, (off_t)(it->second.offs + offset + done), size - done, (char *)data + done);
    if (n <= 0)
      GGML_ABORT("moe_disk: failed to read %s", ggml_get_name(tensor));
    done += n;
  }
}

void wllama_moe::preload(const ggml_tensor *tensor)
{
  const char *name = ggml_get_name(tensor);
  auto &weight = s_moe_disk_weights.at(name);
  if (weight.ram_id)
    return;
  const size_t size = ggml_nbytes(tensor);
  weight.ram_id = js_moe_store(name, weight.path.c_str(), weight.offs, size);
  if (weight.ram_id <= 0)
    throw std::runtime_error(std::string("Cannot preload MoE tensor ") + name);
  ram_bytes += size;
}

ggml_backend_buffer_type *wllama_moe_disk_buft(const std::vector<std::string> &model_paths, size_t cache_mib)
{
  s_moe_disk_weights.clear();
  wllama_moe::in_ram = js_moe_in_ram();
  wllama_moe::ram_bytes = 0;
  wllama_moe::resident.clear();
  wllama_moe::resident_mib = 0;
  const uint64_t limit = uint64_t(js_moe_resident_mib()) * 1048576;
  using layout = std::array<ggml_type, 3>;
  std::map<int, layout> layouts;
  std::map<int, uint64_t> layers;
  for (const auto &path : model_paths)
  {
    gguf_context *gguf = gguf_init_from_file(path.c_str(), {/*.no_alloc =*/true, /*.ctx =*/nullptr});
    if (!gguf)
      throw std::runtime_error("moe_disk: failed to read " + path);
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf); i++)
    {
      const char *name = gguf_get_tensor_name(gguf, i);
      s_moe_disk_weights[name] = {path, gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, i)};
      int il;
      if (limit && sscanf(name, "blk.%d.", &il) == 1 && il >= 0 && il < 40)
      {
        const int part = strstr(name, ".ffn_up_exps.weight") ? 0 :
                         strstr(name, ".ffn_gate_exps.weight") ? 1 :
                         strstr(name, ".ffn_down_exps.weight") ? 2 : -1;
        if (part >= 0)
        {
          layouts[il][part] = gguf_get_tensor_type(gguf, i);
          layers[il] += gguf_get_tensor_size(gguf, i);
        }
      }
    }
    gguf_free(gguf);
  }

  // Qwen4 MTP has no MoE cache. Leave its prediction block on the model device.
  if (wllama_webgpu_mtp && s_moe_disk_weights.count("blk.40.nextn.eh_proj.weight"))
    wllama_moe::resident = "40";

  // Each whole layer saves a round trip for routing IDs. Keep the smallest ones first.
  if (layers.size() == 40)
  {
    std::vector<std::pair<uint64_t, int>> order;
    // Qwen4 has 256 experts per layer. Each active layout needs one bank
    // of 256 slots plus the backend's extra slot for large microbatches.
    std::map<layout, int> counts;
    uint64_t reserve = 0;
    const uint64_t budget = uint64_t(cache_mib) * 1048576;
    for (const auto &[il, size] : layers)
    {
      order.emplace_back(size, il);
      if (++counts[layouts.at(il)] == 1)
        reserve += size + size / 256;
    }
    const bool wide = reserve <= budget;
    std::sort(order.begin(), order.end());
    uint64_t bytes = 0;
    for (const auto &[size, il] : order)
    {
      if (bytes + size > limit || il == order.back().second)
        break;
      auto &count = counts.at(layouts.at(il));
      const uint64_t release = count == 1 ? size + size / 256 : 0;
      if (wide && bytes + size + reserve - release > budget)
        continue;
      reserve -= release;
      --count;
      bytes += size;
      if (!wllama_moe::resident.empty())
        wllama_moe::resident += "|";
      wllama_moe::resident += std::to_string(il);
    }
    wllama_moe::resident_mib = (bytes + 1048575) / 1048576;
  }

  static ggml_backend_buffer_i buffer_iface = {
      /* .free_buffer   = */ nullptr,
      /* .get_base      = */ [](ggml_backend_buffer_t) { return (void *)MOE_DISK_BASE; },
      /* .init_tensor   = */ nullptr,
      /* .memset_tensor = */ [](ggml_backend_buffer_t, ggml_tensor *, uint8_t, size_t, size_t) {},
      // The loader skips this copy unless it checks the tensor data.
      /* .set_tensor    = */ [](ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) {},
      /* .get_tensor    = */ moe_disk_get_tensor,
      /* .set_tensor_2d = */ nullptr,
      /* .get_tensor_2d = */ nullptr,
      /* .cpy_tensor    = */ nullptr,
      /* .clear         = */ [](ggml_backend_buffer_t, uint8_t) {},
      /* .reset         = */ nullptr,
      /* .set_tensor_n  = */ nullptr,
      /* .get_tensor_n  = */ nullptr,
      /* .cpy_tensor_n  = */ nullptr,
  };
  static ggml_backend_buffer_type buft = {
      /* .iface = */ {
          /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "MoEDisk"; },
          /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t buft, size_t size) { return ggml_backend_buffer_init(buft, buffer_iface, nullptr, size); },
          /* .alloc_buffer_n   = */ nullptr,
          /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return (size_t)32; },
          // the fake address range must fit in 32 bits
          /* .get_max_size     = */ [](ggml_backend_buffer_type_t) { return (size_t)1 << 30; },
          /* .get_alloc_size   = */ nullptr,
          /* .get_alloc_size_n = */ nullptr,
          /* .is_host          = */ nullptr,
      },
      /* .device  = */ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
      /* .context = */ nullptr,
  };
  return &buft;
}

//
// model load: upload GPU weights in small chunks
//
// Without mmap, llama.cpp copies each GPU tensor through a CPU buffer as big as the tensor (417 MB for the token embedding of a 2B model).
// The wasm heap never shrinks, so this peak stays as page memory after the load.
// The loader has a path with 4 small buffers, but it needs the async, events and host buffer caps, which ggml-webgpu does not report although it implements them.
// So we report them while a model loads, and only then: llama_context reads the same caps to turn on pipeline parallelism.
//

static bool loading_model = false;

static bool is_webgpu(ggml_backend_dev_t dev)
{
  return dev && strcmp(ggml_backend_dev_name(dev), "WebGPU") == 0;
}

// rpc workers (see wllama-rpc-transport.cpp), their devices are named "RPC<n>[<endpoint>]"
static bool is_rpc(ggml_backend_dev_t dev)
{
  return dev && strncmp(ggml_backend_dev_name(dev), "RPC", 3) == 0;
}

extern "C" struct llama_model *__real_llama_model_load_from_file(const char *path_model, struct llama_model_params params);
extern "C" struct llama_model *__wrap_llama_model_load_from_file(const char *path_model, struct llama_model_params params)
{
  loading_model = true;
  struct llama_model *model = __real_llama_model_load_from_file(path_model, params);
  loading_model = false;
  return model;
}

extern "C" struct llama_model *__real_llama_model_load_from_splits(const char **paths, size_t n_paths, struct llama_model_params params);
extern "C" struct llama_model *__wrap_llama_model_load_from_splits(const char **paths, size_t n_paths, struct llama_model_params params)
{
  loading_model = true;
  struct llama_model *model = __real_llama_model_load_from_splits(paths, n_paths, params);
  loading_model = false;
  return model;
}

extern "C" void __real_ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props *props);
extern "C" void __wrap_ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props *props)
{
  __real_ggml_backend_dev_get_props(device, props);
  if (loading_model && (is_webgpu(device) || is_rpc(device)))
  {
    props->caps.async = true;
    props->caps.events = true;
    props->caps.host_buffer = true;
  }
}

extern "C" ggml_backend_buffer_type_t __real_ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device);
extern "C" ggml_backend_buffer_type_t __wrap_ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device)
{
  ggml_backend_buffer_type_t buft = __real_ggml_backend_dev_host_buffer_type(device);
  if (!buft && loading_model && (is_webgpu(device) || is_rpc(device)))
  {
    // WriteBuffer() (WebGPU) and set_tensor_async (ggml-rpc) copy the data at call time, so plain CPU memory works as a staging buffer
    return ggml_backend_cpu_buffer_type();
  }
  return buft;
}

//
// fit: memory sizes in KiB
//
// llama.cpp adds memory sizes in size_t. On wasm32 a sum above 4GB wraps around, so the fit (common/fit.cpp) sees a part of 6GB as 2GB.
// While wllama_mem_kib is set, the 3 functions that give memory sizes to llama.cpp return KiB instead of bytes. Only the fit sets it, it allocates nothing.
//

bool wllama_mem_kib = false;
size_t wllama_fit_gpu_mem = 0;

static size_t to_kib(uint64_t bytes)
{
  return (size_t)((bytes + 1023) / 1024);
}

extern "C" size_t __real_ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context *ctx, ggml_backend_buffer_type_t buft);
extern "C" size_t __wrap_ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context *ctx, ggml_backend_buffer_type_t buft)
{
  if (!wllama_mem_kib)
    return __real_ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
  uint64_t total = 0;
  for (struct ggml_tensor *t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t))
  {
    total += ggml_backend_buft_get_alloc_size_n(buft, &t, 1);
  }
  return to_kib(total);
}

extern "C" void __real_ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph *measure_graph, size_t *sizes);
extern "C" void __wrap_ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph *measure_graph, size_t *sizes)
{
  __real_ggml_backend_sched_reserve_size(sched, measure_graph, sizes);
  for (int i = 0; wllama_mem_kib && i < ggml_backend_sched_get_n_backends(sched); i++)
  {
    sizes[i] = to_kib(sizes[i]);
  }
}

extern "C" void __real_ggml_backend_dev_memory(ggml_backend_dev_t device, size_t *free, size_t *total);
extern "C" void __wrap_ggml_backend_dev_memory(ggml_backend_dev_t device, size_t *free, size_t *total)
{
  __real_ggml_backend_dev_memory(device, free, total);
  if (sizeof(size_t) < sizeof(uint64_t) && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU)
  {
    // a wasm instance has 4GB. ggml-cpu multiplies the page count by the page size, which gives 0 in 32 bits
    *free = *total = SIZE_MAX;
  }
  // with a limit on WebGPU, the default split (by free memory) puts all layers on WebGPU: this is over the limit, so the fit always places the layers itself
  if (wllama_fit_gpu_mem > 0 && loading_model && is_rpc(device))
  {
    *free = 0;
  }
  if (wllama_mem_kib)
  {
    *free /= 1024;
    *total /= 1024;
    if (wllama_fit_gpu_mem > 0 && is_webgpu(device))
    {
      *free = *total = wllama_fit_gpu_mem;
    }
  }
}

//
// WebGPU: skip queue waits when the queue is idle
//
// ggml-webgpu waits for the queue on each ggml_backend_synchronize(), about 15 times per token, even when nothing was submitted since the last wait.
// Each wait is slow on the web (100 ms on Firefox, see src/patch/webgpu-poll.js), so we return at once when all submits are already complete.
// Assumes one queue, used only from the thread that created it (true for emdawnwebgpu).
//

#ifdef WLLAMA_PATCH_WEBGPU

#include <webgpu/webgpu.h>

extern "C"
{
  void __real_wgpuQueueSubmit(WGPUQueue queue, size_t count, const WGPUCommandBuffer *commands);
  WGPUFuture __real_wgpuQueueOnSubmittedWorkDone(WGPUQueue queue, WGPUQueueWorkDoneCallbackInfo info);
  WGPUFuture __real_wgpuBufferMapAsync(WGPUBuffer buffer, WGPUMapMode mode, size_t offset, size_t size, WGPUBufferMapCallbackInfo info);
  WGPUWaitStatus __real_wgpuInstanceWaitAny(WGPUInstance instance, size_t count, WGPUFutureWaitInfo *futures, uint64_t timeout_ns);
  WGPUStatus __real_wgpuAdapterGetLimits(WGPUAdapter adapter, WGPULimits *limits);
}

static uint64_t n_submitted = 0;
static uint64_t n_completed = 0; // submits [1, n_completed] are complete

// future returned for a skipped wait, it is always complete
static constexpr uint64_t COMPLETED_FUTURE_ID = UINT64_MAX;

// wraps a callback, to record which submits are complete when it runs
template <typename callback_t, typename status_t, status_t success>
struct wllama_wgpu_callback
{
  callback_t callback;
  void *userdata1;
  void *userdata2;
  uint64_t n_submitted_at_call;

  static void call(status_t status, WGPUStringView message, void *self_ptr, void *)
  {
    auto *self = (wllama_wgpu_callback *)self_ptr;
    if (status == success)
    {
      n_completed = std::max(n_completed, self->n_submitted_at_call);
    }
    self->callback(status, message, self->userdata1, self->userdata2);
    delete self;
  }

  template <typename info_t>
  static info_t wrap(info_t info)
  {
    if (info.callback)
    {
      info.userdata1 = new wllama_wgpu_callback{info.callback, info.userdata1, info.userdata2, n_submitted};
      info.userdata2 = nullptr;
      info.callback = call;
    }
    return info;
  }
};

using work_done_callback = wllama_wgpu_callback<WGPUQueueWorkDoneCallback, WGPUQueueWorkDoneStatus, WGPUQueueWorkDoneStatus_Success>;
// ggml maps a staging buffer right after it submits the copy to it, so a completed map means all earlier submits are complete
using map_callback = wllama_wgpu_callback<WGPUBufferMapCallback, WGPUMapAsyncStatus, WGPUMapAsyncStatus_Success>;

extern "C" void __wrap_wgpuQueueSubmit(WGPUQueue queue, size_t count, const WGPUCommandBuffer *commands)
{
  n_submitted++;
  __real_wgpuQueueSubmit(queue, count, commands);
}

extern "C" WGPUFuture __wrap_wgpuQueueOnSubmittedWorkDone(WGPUQueue queue, WGPUQueueWorkDoneCallbackInfo info)
{
  // WriteBuffer() is not counted: it copies the data at call time and the queue keeps the order
  if (n_completed == n_submitted && info.mode == WGPUCallbackMode_AllowSpontaneous)
  {
    if (info.callback)
    {
      info.callback(WGPUQueueWorkDoneStatus_Success, WGPUStringView{nullptr, 0}, info.userdata1, info.userdata2);
    }
    return WGPUFuture{COMPLETED_FUTURE_ID};
  }
  return __real_wgpuQueueOnSubmittedWorkDone(queue, work_done_callback::wrap(info));
}

extern "C" WGPUFuture __wrap_wgpuBufferMapAsync(WGPUBuffer buffer, WGPUMapMode mode, size_t offset, size_t size, WGPUBufferMapCallbackInfo info)
{
  return __real_wgpuBufferMapAsync(buffer, mode, offset, size, map_callback::wrap(info));
}

extern "C" WGPUWaitStatus __wrap_wgpuInstanceWaitAny(WGPUInstance instance, size_t count, WGPUFutureWaitInfo *futures, uint64_t timeout_ns)
{
  // emdawnwebgpu rejects unknown futures, so do not pass COMPLETED_FUTURE_ID to it
  bool any_completed = false;
  for (size_t i = 0; i < count; i++)
  {
    if (futures[i].future.id == COMPLETED_FUTURE_ID)
    {
      futures[i].completed = true;
      any_completed = true;
    }
  }
  if (any_completed)
  {
    return WGPUWaitStatus_Success;
  }
  return __real_wgpuInstanceWaitAny(instance, count, futures, timeout_ns);
}

// ggml adds the tensor sizes of one buffer in size_t, and only starts a new buffer above maxBufferSize
// on wasm32, a limit near 4GB lets this sum wrap around, so a model with more than 4GB on the GPU gets a buffer that is too small
// 2GB keeps the sum of a buffer and the next tensor under 4GB; ggml then uses more buffers
static const uint64_t WGPU_MAX_BUFFER_SIZE_32 = 0x7fff0000;
extern "C" WGPUStatus __wrap_wgpuAdapterGetLimits(WGPUAdapter adapter, WGPULimits *limits)
{
  WGPUStatus status = __real_wgpuAdapterGetLimits(adapter, limits);
  if (status == WGPUStatus_Success && sizeof(size_t) < sizeof(uint64_t))
  {
    limits->maxBufferSize = std::min(limits->maxBufferSize, WGPU_MAX_BUFFER_SIZE_32);
    limits->maxStorageBufferBindingSize = std::min(limits->maxStorageBufferBindingSize, WGPU_MAX_BUFFER_SIZE_32);
  }
  return status;
}

#endif // WLLAMA_PATCH_WEBGPU
