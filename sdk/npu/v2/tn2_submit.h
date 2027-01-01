#pragma once
#include "tiny_npu.h"

// Word count includes END. Poll and timeout semantics are common to both CSRs.
int tn2_submit(uint32_t list, uint32_t words);
