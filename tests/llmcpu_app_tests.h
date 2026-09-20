/* llmcpu_app_tests.h - the suites of the llmcpu app's test program, all in llmcpu_app_tests.c: the command line
 * (llmcpu_app_cli), finding and naming models and the files the app maps and replaces (llmcpu_app_models), the chat's
 * commands and summary line, the console, Ctrl-C, the threads and chats with a tiny model (llmcpu_app_chat), and the
 * diagnostic modes (llmcpu_app_devtools). */

#ifndef LLMCPU_APP_TESTS_H
#define LLMCPU_APP_TESTS_H

#include "dd_test.h"

extern const dd_test_suite llmcpu_app_cli_suite;
extern const dd_test_suite llmcpu_app_models_suite;
extern const dd_test_suite llmcpu_app_chat_suite;
extern const dd_test_suite llmcpu_app_devtools_suite;

#endif
