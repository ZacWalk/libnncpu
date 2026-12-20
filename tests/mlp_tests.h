/* mlp_tests.h - the suites mlp's test program runs, all defined by mlp_tests.c: making and sizing models, training
 * them, and their checkpoints. */

#ifndef MLP_TESTS_H
#define MLP_TESTS_H

#include "dd_test.h"

extern const dd_test_suite mlp_model_suite;
extern const dd_test_suite mlp_training_suite;
extern const dd_test_suite mlp_checkpoint_suite;

#endif
