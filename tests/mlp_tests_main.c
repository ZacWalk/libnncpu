/* mlp_tests_main.c - runs mlp's suites: the cases the command line names, or all of them, each with a tally of its own
 * (dd_test.h). */

#include "mlp_tests.h"

int main(int argc, char** argv)
{
	static const dd_test_suite* const suites[] = {&mlp_model_suite, &mlp_training_suite, &mlp_checkpoint_suite};
	return dd_test_main(argc, argv, suites, sizeof suites / sizeof suites[0]);
}

/* The crash handlers, which need the system's headers. */
#define DD_TEST_MAIN 1
#include "dd_test.h"
