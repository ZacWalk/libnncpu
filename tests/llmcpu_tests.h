/* llmcpu_tests.h - the suites llmcpu's test program runs, each defined by its own file: the public API's plain calls
 * (llmcpu_api_tests.c), the JIT (llmcpu_jit_tests.c), the kernels against plain-C references (llmcpu_kernel_tests.c),
 * the GGUF parser (llmcpu_gguf_tests.c), the tokenizer and chat formats (llmcpu_vocab_tests.c), and models and
 * sessions made from synthetic GGUF files (llmcpu_model_tests.c). */

#ifndef LLMCPU_TESTS_H
#define LLMCPU_TESTS_H

#include "dd_test.h"

extern const dd_test_suite llmcpu_api_suite;
extern const dd_test_suite llmcpu_jit_suite;
extern const dd_test_suite llmcpu_kernel_suite;
extern const dd_test_suite llmcpu_gguf_suite;
extern const dd_test_suite llmcpu_vocab_suite;
extern const dd_test_suite llmcpu_model_suite;

#endif
