#pragma once

#include "cumetal/ir/ir.h"

#include <string_view>

namespace cumetal::metal::detail {

// Apple's GPU compiler miscompiles a 32-bit division or remainder when it folds
// the dividend to a constant late: it converts the dividend to float and trusts
// the rounded value, so 0xffffffffu / 3u comes back as 0xd555557e and, once the
// divisor folds too, 0xef6cbfc5u / 3u as 0x4fceeac4. Signed divisions and 64-bit
// ones it narrows to 32 bits fail the same way. Both offline and runtime
// compilation do it.
//
// The emitter routes marked divisions through a helper that estimates the
// reciprocal of the divisor and corrects the quotient in integer arithmetic,
// never using the native operator on 32-bit values. The helper is noinline:
// inlined into a large kernel it can crash Apple's back end. Divisions whose
// dividend depends on memory, kernel parameters or thread coordinates cannot
// fold and are left alone, as are small immediates and constant divisors.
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
