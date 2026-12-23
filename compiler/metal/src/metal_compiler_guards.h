#pragma once

#include "cumetal/ir/ir.h"

#include <string_view>

namespace cumetal::metal::detail {

// Apple's GPU compiler miscompiles an unsigned 32-bit division or remainder
// whose dividend it can fold to a constant in [0xffffff80, 0xffffffff]: it
// converts the dividend to float, where those values round up to 2^32, and
// 0xffffffffu / 3u comes back as 0xd555557e. A 64-bit division it narrows to
// 32 bits fails the same way. Both offline and runtime compilation do it.
//
// Halving the dividend first keeps the folded constant below 2^31 and is exact,
// so the emitter routes marked divisions through a helper that does that. It
// costs a few instructions; divisions whose dividend depends on memory, kernel
// parameters or thread coordinates cannot fold and are left alone.
inline constexpr std::string_view kGuardedDividendAttribute = "guarded_dividend";

void mark_foldable_dividends(ir::Function& function);

// The same compiler treats a 16-bit value sign-extended to 32 bits as if it were
// zero-extended when it counts bits: popcount(uint(int(short(-1)))) is 16 and
// clz of it is 16 rather than 0. Both words of a 64-bit count are affected.
// Marked clz and popcount calls count each half-word separately. Operands that
// mix in a full-width load keep the native instruction.
inline constexpr std::string_view kGuardedBitCountAttribute = "guarded_bit_count";

bool is_bit_count(const ir::Operation& operation);
void mark_narrow_bit_counts(ir::Function& function);

} // namespace cumetal::metal::detail
