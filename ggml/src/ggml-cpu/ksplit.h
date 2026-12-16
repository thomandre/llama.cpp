#pragma once

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

ggml_backend_buffer_type_t ggml_backend_cpu_ksplit_buffer_type(void);
bool ggml_backend_cpu_ksplit_enabled(void);

#ifdef __cplusplus
}
#endif
