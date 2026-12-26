// What the Mojo compiler's passes cost, and the IR between them, from the
// installed (stripped) compiler. See tools/COMPILE_PROFILING.md.
//
//     g++ -shared -fPIC -O1 tools/ir_passes.cpp -o SCRATCH/ir_passes.so -ldl
//     MODULAR_CACHE_DIR=$(mktemp -d) pixi run env LD_PRELOAD=SCRATCH/ir_passes.so
//         .pixi/envs/default/bin/mojo build --num-threads 1 -I PKG file.mojo -o out
//
// prints the CPU seconds of each pass over the whole module to stderr. With
// IR_PASS=9 it prints the module in front of the ninth pass to stdout instead:
// up to gigabytes, so pipe it into something that counts.
//
// It adds an instrumentation to every mlir::PassManager through the exported
// symbols of libMLIR.so. The two classes below repeat what is needed of MLIR's
// layout; checked against Mojo 1.3.0. A crash at the start means it changed.

#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include <string>
#include <vector>

struct StringRef {
  const char *data;
  size_t size;
};

template <class F> static F symbol(const char *name) {
  void *p = dlsym(RTLD_DEFAULT, name);
  if (!p) {
    fprintf(stderr, "ir_passes: no symbol %s\n", name);
    exit(1);
  }
  return (F)p;
}

// mlir::Pass: two destructors, then getName().
static std::string pass_name(void *pass) {
  auto get = (StringRef(*)(void *))((*(void ***)pass)[2]);
  StringRef s = get(pass);
  return std::string(s.data, s.size);
}

static void print_op(void *op) {
  alignas(16) char flags[512] = {0}; // an mlir::OpPrintingFlags, with room
  symbol<void (*)(void *)>("_ZN4mlir15OpPrintingFlagsC1Ev")(flags);
  symbol<void *(*)(void *, bool)>("_ZN4mlir15OpPrintingFlags14assumeVerifiedEb")(
      flags, true);
  void *out = symbol<void *(*)()>("_ZN4llvm4outsEv")();
  symbol<void (*)(void *, void *, void *)>(
      "_ZN4mlir9Operation5printERN4llvm11raw_ostreamERKNS_15OpPrintingFlagsE")(
      op, out, flags);
}

static double cpu_now() {
  timespec t;
  clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static thread_local std::vector<double> starts;

// mlir::PassInstrumentation's virtual functions, in order.
struct Passes {
  struct Row {
    std::string name;
    double seconds;
  };
  std::vector<Row> rows;
  pthread_t owner = pthread_self();
  int index = 0;
  int print_at = getenv("IR_PASS") ? atoi(getenv("IR_PASS")) : 0;

  bool top() { return starts.empty() && pthread_equal(owner, pthread_self()); }

  virtual ~Passes() {}
  virtual void unknown(void *, void *) {}
  virtual void before_pipeline(void *, void *) {}
  virtual void after_pipeline(void *, void *) {}
  virtual void before_pass(void *, void *op) {
    if (top() && ++index == print_at) {
      print_op(op);
      fflush(stdout);
    }
    starts.push_back(cpu_now());
  }
  virtual void after_pass(void *pass, void *) {
    if (starts.empty())
      return;
    double d = cpu_now() - starts.back();
    starts.pop_back();
    if (top())
      rows.push_back({pass_name(pass), d});
  }
  virtual void after_pass_failed(void *, void *) {}
  virtual void before_analysis(StringRef, void *, void *) {}
  virtual void after_analysis(StringRef, void *, void *) {}
  virtual void spare1(void *, void *) {}
  virtual void spare2(void *, void *) {}
};

extern "C" bool _ZN4mlir11PassManager3runEPNS_9OperationE(void *manager,
                                                          void *op) {
  auto real = (bool (*)(void *, void *))dlsym(
      RTLD_NEXT, "_ZN4mlir11PassManager3runEPNS_9OperationE");
  auto passes = new Passes; // the manager owns it
  void *owned = passes;
  symbol<void (*)(void *, void *)>(
      "_ZN4mlir11PassManager18addInstrumentationESt10unique_ptrINS_"
      "19PassInstrumentationESt14default_deleteIS2_EE")(manager, &owned);
  bool failed = real(manager, op);
  if (!passes->print_at && passes->rows.size() > 9) // not the tiny pipelines
    for (size_t i = 0; i < passes->rows.size(); i++)
      fprintf(stderr, "%3zu %8.3f %s\n", i + 1, passes->rows[i].seconds,
              passes->rows[i].name.c_str());
  return failed;
}
