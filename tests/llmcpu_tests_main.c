/* llmcpu_tests_main.c - runs llmcpu's suites: the cases the command line names, or all of them, each with a tally of
 * its own (dd_test.h). On a CPU without AVX2, FMA and F16C every case that needs them skips. */

#include "llmcpu_tests.h"

int main(int argc, char** argv)
{
	static const dd_test_suite* const suites[] = {&llmcpu_api_suite,  &llmcpu_jit_suite,   &llmcpu_kernel_suite,
	                                              &llmcpu_gguf_suite, &llmcpu_vocab_suite, &llmcpu_model_suite};
	return dd_test_main(argc, argv, suites, sizeof suites / sizeof suites[0]);
}

/* The crash handlers, which need the system's headers. */
#define DD_TEST_MAIN 1
#include "dd_test.h"
