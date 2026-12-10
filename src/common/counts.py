"""Integer divergence bounds from the ordered skeleton."""
from fractions import Fraction
from math import comb, log2


def divergence(n):
    def positive(i):
        return i * comb(i - 1, (i - 1) // 2)
    return positive(n) + sum(3**(n - i - 1) * positive(i) for i in range(1, n))


def tight(n):
    return divergence(n) - 2 * (n >= 5)


def lower(n):
    return {2: 3, 3: 11, 4: 33, 5: 103}[n] if n <= 5 else 103 * 3**(n - 5)


def constant_log2(epsilon):
    k = -(-epsilon.denominator // epsilon.numerator)
    return 1 + (k * k + 1) * log2(k) + (k - 1) * log2(2 * k**3 + 1)


def rational_text(num, den):
    return str(Fraction(num, den))
