/* llmcpu_app_tests_main.c - runs the llmcpu app's suites: the cases the command line names, or all of them, each with a
 * tally of its own (dd_test.h). On a CPU without AVX2, FMA and F16C the cases that make a model skip. */

#include "llmcpu_app_tests.h"

int main(int argc, char** argv)
{
	static const dd_test_suite* const suites[] = {&llmcpu_app_cli_suite, &llmcpu_app_models_suite,
	                                              &llmcpu_app_chat_suite, &llmcpu_app_devtools_suite};
	return dd_test_main(argc, argv, suites, sizeof suites / sizeof suites[0]);
}

/* The crash handlers, which need the system's headers. */
#define DD_TEST_MAIN 1
#include "dd_test.h"
