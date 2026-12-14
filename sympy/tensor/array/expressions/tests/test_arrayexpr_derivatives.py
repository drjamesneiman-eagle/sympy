from __future__ import annotations
import pytest
from itertools import product
from math import prod
from unittest.mock import patch
from sympy import (exp, expand, log, Matrix, Array, derive_by_array, ImmutableMatrix,
    ImmutableDenseNDimArray, simplify, Transpose, Inverse, Determinant, MatPow, ZeroMatrix,
    Trace, atan2, Sum)
from sympy.combinatorics.permutations import Permutation
from sympy.core.add import Add
from sympy.core.numbers import Integer
from sympy.core.symbol import symbols, Dummy, Symbol
from sympy.core.function import Derivative, Function, Lambda
from sympy.functions.elementary.trigonometric import (cos, sin)
from sympy.functions.special.tensor_functions import KroneckerDelta
from sympy.matrices.expressions.funcmatrix import FunctionMatrix
from sympy.matrices.expressions.diagonal import DiagMatrix, DiagonalMatrix
from sympy.matrices.expressions.matexpr import MatrixExpr, MatrixSymbol, MatrixElement
from sympy.matrices.expressions.matmul import MatMul
from sympy.matrices.expressions.special import Identity, MatrixUnit
from sympy.matrices.expressions.fourier import DFT
from sympy.matrices.expressions.permutation import PermutationMatrix
from sympy.testing.pytest import raises
from sympy.matrices.expressions.applyfunc import ElementwiseApplyFunction
from sympy.matrices.expressions.matadd import MatAdd
from sympy.tensor.indexed import Idx, IndexedBase
from sympy.tensor.array.expressions import arrayexpr_derivatives
from sympy.tensor.array.expressions.array_component import _select_component
from sympy.tensor.array.expressions.array_expressions import (
    ArraySymbol, ArrayTensorProduct, PermuteDims, ArrayAdd, ArrayDiagonal, ArrayElement,
    ArrayElementwiseApplyFunc, ArrayContraction, Reshape, ZeroArray, OneArray,
    _permute_dims, get_shape, _is_plain_scalar
)
from sympy.tensor.array.expressions.arrayexpr_derivatives import (
    array_derive,
    _lift_captured_coefficients_impl,
    _lift_captured_coefficients,
    _requires_matrix_power_preservation,
    _normalize_scalar_components,
    _is_eligible_scalar,
    _lift_dependent_scalar,
    _multiply_participating_matrices,
    _lift_matrix_product,
)

k = symbols("k")

I = Identity(k)
X = MatrixSymbol("X", k, k)
x = MatrixSymbol("x", k, 1)

A = MatrixSymbol("A", k, k)
B = MatrixSymbol("B", k, k)
C = MatrixSymbol("C", k, k)
D = MatrixSymbol("D", k, k)

A1 = ArraySymbol("A", (3, 2, k))


def test_arrayexpr_derivatives1():

    res = array_derive(X, X)
    assert res == PermuteDims(ArrayTensorProduct(I, I), [0, 2, 1, 3])

    cg = ArrayTensorProduct(A, X, B)
    res = array_derive(cg, X)
    assert res == _permute_dims(
        ArrayTensorProduct(I, A, I, B),
        [0, 4, 2, 3, 1, 5, 6, 7])

    cg = ArrayContraction(X, (0, 1))
    res = array_derive(cg, X)
    assert res == ArrayContraction(ArrayTensorProduct(I, I), (1, 3))

    cg = ArrayDiagonal(X, (0, 1))
    res = array_derive(cg, X)
    assert res == ArrayDiagonal(ArrayTensorProduct(I, I), (1, 3))

    cg = ElementwiseApplyFunction(sin, X)
    res = array_derive(cg, X)
    assert res.dummy_eq(ArrayDiagonal(
        ArrayTensorProduct(
            ElementwiseApplyFunction(cos, X),
            I,
            I
        ), (0, 3), (1, 5)))

    cg = ArrayElementwiseApplyFunc(sin, X)
    res = array_derive(cg, X)
    assert res.dummy_eq(ArrayDiagonal(
        ArrayTensorProduct(
            I,
            I,
            ArrayElementwiseApplyFunc(cos, X)
        ), (1, 4), (3, 5)))

    res = array_derive(A1, A1)
    assert res == PermuteDims(
        ArrayTensorProduct(Identity(3), Identity(2), Identity(k)),
        [0, 2, 4, 1, 3, 5]
    )

    cg = ArrayElementwiseApplyFunc(sin, A1)
    res = array_derive(cg, A1)
    assert res.dummy_eq(ArrayDiagonal(
        ArrayTensorProduct(
            Identity(3), Identity(2), Identity(k),
            ArrayElementwiseApplyFunc(cos, A1)
        ), (1, 6), (3, 7), (5, 8)
    ))

    cg = Reshape(A, (k**2,))
    res = array_derive(cg, A)
    assert res == Reshape(PermuteDims(ArrayTensorProduct(I, I), [0, 2, 1, 3]), (k, k, k**2))


def test_array_derive_with_common_matrices():
    expr = Matrix([[k, k**2], [sin(k), exp(k)]])
    assert array_derive(expr, Matrix([k])) == Array([[[[1, 2*k], [cos(k), exp(k)]]]])

    I2 = Identity(2)
    expr = MatrixSymbol("M", 2, 2)
    assert array_derive(expr, expr) == PermuteDims(ArrayTensorProduct(I2, I2), [0, 2, 1, 3])


# These matrix expression classes lack conversion implementations.
# They are not currently converted by convert_matrix_to_array.
def test_array_derive_with_general_matrix_fallback():
    i, j = symbols('i j', integer=True)
    M = MatrixSymbol('M', 3, 3)
    expr = FunctionMatrix(3, 3, Lambda((i, j), i + j))
    assert array_derive(expr, M) == ZeroArray(3, 3, 3, 3)
    Z = ArraySymbol('Z', (2, 3))
    expr = DFT(3)
    assert array_derive(expr, Z) == ZeroArray(2, 3, 3, 3)
    expr = PermutationMatrix(Permutation(1, 2, 0))
    assert array_derive(expr, M) == ZeroArray(3, 3, 3, 3)


def test_array_derive_with_dependent_unconverted_matrix():
    i, j = symbols('i j', integer=True)
    M = MatrixSymbol('M', 3, 3)
    expr = FunctionMatrix(3, 3, Lambda((i, j), M[i, j]))
    raises(NotImplementedError, lambda: array_derive(expr, M))


def test_array_derive_permutedims_non_matrix():
    # The PermuteDims derivative rule must not assume a rank-2 operand: it
    # prepends rank(x) axes, so those must be fixed and the permutation shifted
    # by rank(x).  Previously this was hardcoded for a matrix (rank 2) and
    # crashed for any other rank.  See the ArrayContraction/ArrayDiagonal rules,
    # which already handle this correctly.
    A3 = ArraySymbol("A", (2, 2, 2))
    expr = PermuteDims(A3, [1, 2, 0])
    res = array_derive(expr, A3)
    # the derivative of a rank-3 array w.r.t. itself has rank 6
    assert res.as_explicit() == derive_by_array(expr.as_explicit(), A3.as_explicit())


def test_array_derive_matrix_element_of_composite_parent():
    # The MatrixElement rule used to return MatrixUnit(...) for *any*
    # MatrixElement, i.e. it silently pretended ``expr.parent`` was ``x``.
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)

    # fast path: element of x itself
    assert array_derive(M[1, 0], M) == MatrixUnit(2, 2, 1, 0)

    # (M*N)[0, 0] would auto-expand for concrete shapes, so build the
    # unevaluated MatrixElement directly:
    res = array_derive(MatrixElement(M*N, 0, 0), M)
    assert res.shape == (2, 2)
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    Nexp = ImmutableMatrix(2, 2, symbols("n:4"))
    repl = dict(zip(list(M), list(Mexp)))
    repl.update(dict(zip(list(N), list(Nexp))))
    expected = derive_by_array((Mexp*Nexp)[0, 0], ImmutableDenseNDimArray(Mexp))
    assert ImmutableDenseNDimArray(res.as_explicit().subs(repl)) == expected


def test_array_derive_independent_array_tensor_product():
    A = ArraySymbol("A", (2, 3))
    B = ArraySymbol("B", (4, 5))
    C = ArraySymbol("C", (6, 7))
    expr = ArrayTensorProduct(B, C)
    result = array_derive(expr, A)
    assert result == ZeroArray(2, 3, 4, 5, 6, 7)


def test_array_derive_elementwise_captured_axis_order():
    d = Dummy("d")
    cases = (
        ((2, 3), (4,)),
        ((3,), (2, 4)),
        ((2, 2, 3), (4,)),
        ((2, 3), (3, 2)),
        ((2, 3), (2, 4)),
        ((3,), (3,)),
        ((2, 3), (2, 3)),
        ((2, 2, 2), (2, 2, 2)),
    )

    for differentiation_shape, output_shape in cases:
        X = ArraySymbol("X", differentiation_shape)
        U = ArraySymbol("U", output_shape)
        gamma = tuple(n - 1 for n in differentiation_shape)
        expr = ArrayElementwiseApplyFunc(
            Lambda(d, d**2 * ArrayElement(X, gamma)),
            U,
        )
        derivative = array_derive(expr, X)
        expected_shape = differentiation_shape + output_shape
        assert derivative.shape == expected_shape

        actual = derivative.as_explicit()
        expected = Array([
            U[beta]**2 if alpha == gamma else 0
            for alpha in product(
                *(range(n) for n in differentiation_shape)
            )
            for beta in product(
                *(range(n) for n in output_shape)
            )
        ], expected_shape)
        assert actual == expected


def test_array_derive_elementwise_both_contributions_axis_order():
    d = Dummy("d")

    cases = (
        ((3,), (3,)),
        ((2, 3), (2, 3)),
        ((2, 2, 2), (2, 2, 2)),
        ((2, 3), (6,)),
    )

    for differentiation_shape, output_shape in cases:
        X = ArraySymbol("X", differentiation_shape)
        differentiation_indices = list(product(
            *(range(n) for n in differentiation_shape)
        ))
        output_indices = list(product(
            *(range(n) for n in output_shape)
        ))
        gamma = differentiation_indices[-1]
        operand = (
            X if differentiation_shape == output_shape
            else Reshape(X, output_shape)
        )
        expr = ArrayElementwiseApplyFunc(
            Lambda(d, d**2 * ArrayElement(X, gamma)),
            operand,
        )
        derivative = array_derive(expr, X)
        expected_shape = differentiation_shape + output_shape
        assert derivative.shape == expected_shape

        x = Array(
            range(2, 2 + prod(differentiation_shape)),
            differentiation_shape,
        )
        replacements = {
            ArrayElement(X, index): x[index]
            for index in differentiation_indices
        }
        # Expand symbolically before numerical specialization.
        actual = derivative.as_explicit().xreplace(replacements)
        # Reshape preserves row-major component ordering.
        coordinate_map = dict(zip(
            output_indices, differentiation_indices
        ))
        expected = Array([
            (
                2*x[coordinate_map[beta]]*x[gamma]
                if alpha == coordinate_map[beta]
                else 0
            )
            +
            (
                x[coordinate_map[beta]]**2
                if alpha == gamma
                else 0
            )
            for alpha in differentiation_indices
            for beta in output_indices
        ], expected_shape)
        assert actual == expected


def test_array_derive_elementwise_captured_rank_zero_output():
    d = Dummy("d")
    X = ArraySymbol("X", (2, 3))
    U = ArraySymbol("U", ())
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, d**2 * ArrayElement(X, (1, 2))),
        U,
    )
    derivative = array_derive(expr, X)
    assert derivative.shape == (2, 3)

    actual = derivative.xreplace({
        X: Array([[2, 3, 4], [5, 6, 7]]),
        U: Array([3], ()),
    }).as_explicit()
    expected = Array([
        [0, 0, 0],
        [0, 0, 9],
    ])
    assert actual == expected


def test_array_element_zero_derivative_matrix_expression():
    M = MatrixSymbol('M', 2, 2)
    expr = ArrayElement(DiagonalMatrix(M), (0, 1))
    result = array_derive(expr, M)
    assert isinstance(result, ZeroArray)
    assert result.shape == (2, 2)


def test_normalize_scalar_components_nested():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 2))
    inner = ArrayElement(
        ArrayTensorProduct(d, A), (1, 0)
    )
    outer = ArrayElement(
        ArrayTensorProduct(inner, A), (0, 1)
    )
    expr = outer**2 + 1
    expected = d**2*A[1, 0]**2*A[0, 1]**2 + 1
    result = _normalize_scalar_components(expr, d)
    assert expand(result - expected) == 0
    assert result.free_symbols == expected.free_symbols
    assert get_shape(result) == ()


def test_normalize_scalar_components_independent():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 2))
    M = MatrixSymbol("M", 2, 2)
    components = (
        ArrayElement(A, (1, 0)),
        MatrixElement(M, 0, 1),
    )
    for component in components:
        assert _normalize_scalar_components(
            component, d
        ) is component


def test_normalize_scalar_components_matrix_power_preservation():
    d = Dummy("d", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 2)
    assert not _requires_matrix_power_preservation(M)
    assert not _requires_matrix_power_preservation(M**2)
    assert _requires_matrix_power_preservation(M**d)
    assert _requires_matrix_power_preservation(M**(-1))

    expr = MatrixElement(M**d, 0, 1)
    result = _normalize_scalar_components(expr, d)
    assert result == expr

    # Specialization to zero must retain the identity case,
    # including for a singular matrix.
    singular = ImmutableMatrix([[1, 2], [0, 0]])
    assert result.xreplace({
        M: singular,
        d: Integer(0),
    }).doit() == 0
    assert result.xreplace({
        M: singular,
        d: Integer(1),
    }).doit() == 2


def test_normalize_scalar_components_memoization():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 2))
    parent = ArrayTensorProduct(d, A)
    component = ArrayElement(parent, (1, 0))
    expected_component = d*A[1, 0]
    expr = Add(component, component**2, evaluate=False)
    expected = expected_component + expected_component**2
    original_selector = arrayexpr_derivatives._select_component
    calls = []

    def recording_selector(expr, indices, **kwargs):
        calls.append((expr, tuple(indices)))
        return original_selector(expr, indices, **kwargs)

    with patch.object(
        arrayexpr_derivatives,
        "_select_component",
        recording_selector,
    ):
        assert _normalize_scalar_components(expr, d) == expected
        assert calls.count((parent, (1, 0))) == 1

        calls.clear()

        assert _normalize_scalar_components(expr, d) == expected
        assert calls.count((parent, (1, 0))) == 1


def test_normalize_scalar_components_preservation_memoization():
    d = Dummy("d", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 2)
    power = M**d
    expr = (
        MatrixElement(power, 0, 1)
        + MatrixElement(power, 1, 0)
    )
    original_classifier = (
        arrayexpr_derivatives._requires_matrix_power_preservation
    )
    calls = []

    def recording_classifier(expr):
        calls.append(expr)
        return original_classifier(expr)

    with patch.object(
        arrayexpr_derivatives,
        "_requires_matrix_power_preservation",
        recording_classifier,
    ):
        assert _normalize_scalar_components(expr, d) == expr
        assert calls.count(power) == 1

        calls.clear()

        assert _normalize_scalar_components(expr, d) == expr
        assert calls.count(power) == 1


def test_normalize_scalar_components_transformation_cycle():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 2))
    B = ArraySymbol("B", (2, 2))
    first_parent = ArrayTensorProduct(d, A)
    second_parent = ArrayTensorProduct(d, B)
    first_component = ArrayElement(first_parent, (1, 0))
    second_component = ArrayElement(second_parent, (1, 0))
    original_selector = arrayexpr_derivatives._select_component

    def cyclic_selector(expr, indices, **kwargs):
        if expr == first_parent:
            return second_component

        if expr == second_parent:
            return first_component

        return original_selector(expr, indices, **kwargs)

    with patch.object(
        arrayexpr_derivatives,
        "_select_component",
        cyclic_selector,
    ):
        with pytest.raises(
            NotImplementedError,
            match="Recursive scalar component normalization",
        ):
            _normalize_scalar_components(first_component, d)

    assert _normalize_scalar_components(
        first_component, d
    ) == d*A[1, 0]


def test_normalize_scalar_components_transformation_depth():
    d = Dummy("d")
    limit = arrayexpr_derivatives._MAX_TRANSFORMATION_DEPTH
    parents = [
        ArrayTensorProduct(
            d,
            ArraySymbol(f"Depth_{i}", (2, 2)),
        )
        for i in range(limit + 1)
    ]
    components = [
        ArrayElement(parent, (1, 0))
        for parent in parents
    ]
    positions = {
        parent: i
        for i, parent in enumerate(parents)
    }
    original_selector = arrayexpr_derivatives._select_component

    def depth_selector(expr, indices, **kwargs):
        if expr in positions:
            position = positions[expr]

            if position < limit:
                return components[position + 1]

            return d

        return original_selector(expr, indices, **kwargs)

    with patch.object(
        arrayexpr_derivatives,
        "_select_component",
        depth_selector,
    ):
        # Exactly the permitted number of transformations.
        assert _normalize_scalar_components(
            components[1], d
        ) == d

        # One transformation beyond the permitted limit.
        with pytest.raises(
            NotImplementedError,
            match="transformation depth exceeded",
        ):
            _normalize_scalar_components(components[0], d)

    A = ArraySymbol("A", (2, 2))
    component = ArrayElement(
        ArrayTensorProduct(d, A), (1, 0)
    )
    assert _normalize_scalar_components(
        component, d
    ) == d*A[1, 0]


def test_normalize_scalar_components_unsupported_residual():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 2))
    parent = ArrayTensorProduct(d, A)
    component = ArrayElement(parent, (1, 0))
    original_selector = arrayexpr_derivatives._select_component

    def residual_selector(expr, indices, **kwargs):
        if expr == parent:
            return ArrayElement(expr, indices)

        return original_selector(expr, indices, **kwargs)

    with patch.object(
        arrayexpr_derivatives,
        "_select_component",
        residual_selector,
    ):
        with pytest.raises(
            NotImplementedError,
            match="unsupported variable-dependent component",
        ):
            _normalize_scalar_components(component, d)

    assert _normalize_scalar_components(
        component, d
    ) == d*A[1, 0]


def test_normalize_scalar_components_residual_cancellation():
    d = Dummy("d")
    z = Dummy("z")
    A = ArraySymbol("A", (2, 2))
    parent = ArrayTensorProduct(d, A)
    component = ArrayElement(parent, (1, 0))
    negative_parent = ArrayElementwiseApplyFunc(
        Lambda(z, -z),
        parent,
    )
    negative_component = ArrayElement(
        negative_parent, (1, 0)
    )
    expr = Add(
        component,
        negative_component,
        evaluate=False,
    )
    original_selector = arrayexpr_derivatives._select_component

    def cancellation_selector(expr, indices, **kwargs):
        if expr == negative_parent:
            return -ArrayElement(parent, indices)

        if expr == parent:
            return ArrayElement(expr, indices)

        return original_selector(expr, indices, **kwargs)

    with patch.object(
        arrayexpr_derivatives,
        "_select_component",
        cancellation_selector,
    ):
        assert _normalize_scalar_components(expr, d) == 0


def test_normalize_scalar_components_application_safety():
    d = Dummy("d")
    z = Dummy("z")
    x = Symbol("x")
    f = Function("f")
    A = ArraySymbol("A", (2, 2))
    parent = ArrayTensorProduct(d, A)
    unsafe = ArrayElement(
        ArrayElementwiseApplyFunc(
            Lambda(
                z,
                Derivative(f(z, x), x, evaluate=False),
            ),
            parent,
        ),
        (1, 0),
    )

    with pytest.raises(
        NotImplementedError,
        match="substitution-dependent unevaluated derivatives",
    ):
        _normalize_scalar_components(unsafe, d)

    component = ArrayElement(parent, (1, 0))
    assert _normalize_scalar_components(
        component, d
    ) == d*A[1, 0]


def test_is_eligible_scalar():
    d = Dummy("d")
    nc = Symbol("nc", commutative=False)
    A = ArraySymbol("A", (2, 2))
    R = ArraySymbol("R", ())
    M = MatrixSymbol("M", 2, 2)
    assert _is_eligible_scalar(d**2 + 1)
    assert _is_eligible_scalar(MatrixElement(M, 0, 1))
    assert _is_eligible_scalar(ArrayElement(A, (0, 1)))
    assert not _is_eligible_scalar(d*nc)
    assert not _is_eligible_scalar(M)
    assert not _is_eligible_scalar(A)
    assert not _is_eligible_scalar(R)


def test_lift_dependent_scalar_application_safety():
    d = Dummy("d")
    t = Dummy("t")
    k = Dummy("k", integer=True)
    nc = Symbol("nc", commutative=False)
    f = Function("f")
    U = Array([2, 3])
    independent = Derivative(f(t), t, evaluate=False)
    dependent = Derivative(f(d), d, evaluate=False)
    result = _lift_dependent_scalar(
        d + independent, d, U
    )
    assert result.shape == (2,)
    assert _select_component(result, (0,)) == 2 + independent
    assert _select_component(result, (1,)) == 3 + independent

    with pytest.raises(
        NotImplementedError,
        match="unsupported scalar expressions",
    ):
        _lift_dependent_scalar(d*nc, d, U)

    with pytest.raises(
        NotImplementedError,
        match="substitution-dependent unevaluated derivatives",
    ):
        _lift_dependent_scalar(dependent, d, U)

    with pytest.raises(
        NotImplementedError,
        match="conflicting bound variables",
    ):
        _lift_dependent_scalar(
            Sum(d + k, (k, 0, 1)),
            d,
            Array([k, 2]),
        )


def test_lift_diagonal_of_dependent_sum():
    d = Dummy("d")
    A = ArraySymbol("A", (3, 2, 3))
    B = ArraySymbol("B", (3, 2, 3))
    U = ArraySymbol("U", (3,))
    a = Array(range(1, 19), (3, 2, 3))
    b = Array(range(19, 37), (3, 2, 3))
    u = Array([0, 1, 2])
    operand = ArrayAdd(
        ArrayTensorProduct(d, A),
        ArrayTensorProduct(d**2, B),
    )
    expr = ArrayDiagonal(operand, (0, 2))
    expected = Array([
        [
            [
                v*a[j, i, j] + v**2*b[j, i, j]
                for j in range(3)
            ]
            for i in range(2)
        ]
        for v in u
    ])
    _check_lifted_components(
        expr, d, U,
        {A: a, B: b, U: u},
        expected,
    )
    result = _lift_captured_coefficients_impl(expr, d, U)
    assert get_shape(result) == (3, 2, 3)
    assert d not in result.free_symbols


def test_scalar_derive_matrix_expression():
    a = Symbol('a')
    M = MatrixSymbol('M', 2, 2)
    N = MatrixSymbol('N', 2, 2)
    cases = [
        (a**2*M, 2*a*M[0, 0]),
        (a*M, M[0, 0]),
        (sin(a)*M*N,
         cos(a)*(M[0, 0]*N[0, 0] + M[0, 1]*N[1, 0])),
        ((a**2 + sin(a))*M**2,
         (2*a + cos(a))*(M[0, 0]**2 + M[0, 1]*M[1, 0])),
    ]
    for parent, expected in cases:
        expr = ArrayElement(parent, (0, 0))
        assert array_derive(expr, a) == expected


def test_array_derive_array_element_rank_1():
    d = Dummy("d")
    A1 = ArraySymbol("A1", (3,))
    p1 = ArrayElementwiseApplyFunc(Lambda(d, d**2), A1)
    e1 = ArrayElement(p1, (1,))
    assert array_derive(e1, A1).as_explicit() == Array([0, 2*A1[1], 0])


def test_array_derive_array_element_rank_2():
    d = Dummy("d")
    A2 = ArraySymbol("A2", (2, 3))
    p2 = ArrayElementwiseApplyFunc(Lambda(d, d**2), A2)
    e2 = ArrayElement(p2, (1, 2))
    assert array_derive(e2, A2).as_explicit() == Array(
        [[0, 0, 0],
         [0, 0, 2*A2[1, 2]]
         ])


def test_array_derive_array_element_rank_3():
    d = Dummy("d")
    A3 = ArraySymbol("A3", (2, 2, 2))
    p3 = ArrayElementwiseApplyFunc(Lambda(d, d**2), A3)
    e3 = ArrayElement(p3, (1, 0, 1))
    assert array_derive(e3, A3).as_explicit() == Array([
        [[0, 0], [0, 0]],
        [[0, 2*A3[1, 0, 1]], [0, 0]]
        ])


def test_array_derive_array_element_composite_parent():
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    emn = ArrayElement(M*N, (0, 0))
    assert array_derive(emn, M).as_explicit() == Array([
        [N[0, 0], N[1, 0]],
        [0, 0]
        ])
    emm = ArrayElement(M*M, (0, 0))
    assert array_derive(emm, M).as_explicit() == Array([
        [2 * M[0, 0], M[1, 0]],
        [M[0, 1], 0]
    ])


def test_array_derive_array_element_symbolic_indices():
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    i, j = symbols("i j", integer=True, nonnegative=True)
    es = ArrayElement(M*N, (i, j))
    res = array_derive(es, M)
    matrix_element = (M*N)[i, j]
    expected = array_derive(matrix_element, M)
    assert res.shape == (2, 2)
    actual_explicit = res.as_explicit()
    expected_explicit = expected.as_explicit()
    for column in range(2):
        for k in range(2):
            for l in range(2):
                difference = simplify(expand(
                    actual_explicit[k, l].subs(j, column)
                    - expected_explicit[k, l].subs(j, column)
                ))
                assert difference == 0


def test_array_derive_array_element_independent_parent():
    M = MatrixSymbol("M", 2, 2)
    P = ArraySymbol("P", (2, 2))
    ei = ArrayElement(P, (0, 1))
    assert array_derive(ei, M) == ZeroArray(2, 2)


def test_array_derive_array_element_rank_mismatch():
    M = MatrixSymbol("M", 2, 2)
    v = Reshape(M, (4,))
    ev = ArrayElement(v, (1,))
    assert array_derive(ev, M).as_explicit() == Array([
        [0, 1],
        [0, 0]
    ])


def test_array_derive_applyfunc_captured_array_element():
    X = MatrixSymbol("X", 2, 2)
    F = X.applyfunc(lambda z: z**2 * X[0, 0])
    actual = array_derive(F, X).as_explicit()
    expected = Array([
        [
            [
                [
                    2*X[i, j]*X[0, 0]
                    * KroneckerDelta(i, k)
                    * KroneckerDelta(j, l)
                    + X[i, j]**2
                    * KroneckerDelta(k, 0)
                    * KroneckerDelta(l, 0)
                    for j in range(2)
                ]
                for i in range(2)
            ]
            for l in range(2)
        ]
        for k in range(2)
    ])
    assert all(
        simplify(expand(actual[k, l, i, j] - expected[k, l, i, j])) == 0
        for k in range(2)
        for l in range(2)
        for i in range(2)
        for j in range(2)
    )


def test_array_derive_zero_expressions():
    M = MatrixSymbol("M", 2, 2)
    v = ArraySymbol("v", (2,))
    # ZeroArray used to fall into the scalar Expr rule (wrong shape),
    # ZeroMatrix used to raise NotImplementedError:
    assert array_derive(ZeroArray(2, 2), M) == ZeroArray(2, 2, 2, 2)
    assert array_derive(ZeroArray(3,), v) == ZeroArray(2, 3)
    assert array_derive(ZeroMatrix(2, 2), M) == ZeroArray(2, 2, 2, 2)
    assert array_derive(ZeroMatrix(2, 3), v) == ZeroArray(2, 2, 3)
    # MatrixUnit is a constant matrix expression and should
    # differentiate to a zero array like other special matrix expressions.
    assert array_derive(MatrixUnit(2, 3, 1, 2), M) == ZeroArray(2, 2, 2, 3)


def test_array_derive_onearray():
    M = MatrixSymbol("M", 2, 2)
    v = ArraySymbol("v", (2,))
    assert array_derive(OneArray(2, 2), M) == ZeroArray(2, 2, 2, 2)
    assert array_derive(OneArray(3,), v) == ZeroArray(2, 3)
    X = ArraySymbol("X", (1, 1))
    O = OneArray(1)
    res = array_derive(ArrayTensorProduct(O, X), X)
    assert res.shape == (1, 1, 1, 1, 1)
    assert res.as_explicit() == ImmutableDenseNDimArray([[[[[1]]]]])
    res_rev = array_derive(ArrayTensorProduct(X, O), X)
    assert res_rev.shape == (1, 1, 1, 1, 1)
    assert res_rev.as_explicit() == ImmutableDenseNDimArray([[[[[1]]]]])
    X2 = ArraySymbol("X", (2, 3))
    O2 = OneArray(4)
    res2 = array_derive(ArrayTensorProduct(O2, X2), X2)
    assert res2.shape == (2, 3, 4, 2, 3)


def test_array_derive_matrix_rules_non_matrix_x():
    # Transpose/Inverse/Determinant/MatPow rules used to hardcode rank-2 x
    # and crashed for any other rank of the differentiation variable.
    M = MatrixSymbol("M", 2, 2)
    v = ArraySymbol("v", (2,))
    w = ArraySymbol("w", (2, 2, 2))
    for x in (v, w):
        for expr, shape in [(Transpose(M), (2, 2)), (Inverse(M), (2, 2)),
                            (Determinant(M), ()), (MatPow(M, 2), (2, 2))]:
            res = array_derive(expr, x)
            assert res.shape == x.shape + shape
            assert ImmutableDenseNDimArray(res.as_explicit()) == \
                ImmutableDenseNDimArray.zeros(*(x.shape + shape))


def test_array_derive_matrix_rules_rank2_x_numeric():
    # regression: rank-2 x must still match derive_by_array
    M = MatrixSymbol("M", 2, 2)
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    for expr, expl in [(Transpose(M), ImmutableDenseNDimArray(Mexp.T)),
                       (Inverse(M), ImmutableDenseNDimArray(Mexp.inv())),
                       (Determinant(M), Mexp.det())]:
        res = array_derive(expr, M)
        got = ImmutableDenseNDimArray(res.as_explicit().subs(M, Mexp).doit())
        expected = derive_by_array(expl, ImmutableDenseNDimArray(Mexp))
        diff = (got - expected).applyfunc(lambda t: t.simplify())
        assert diff == ImmutableDenseNDimArray.zeros(*expected.shape)


def test_array_derive_ndimarray_symbolic_x():
    # The NDimArray rule used to return a permanently unevaluated Derivative
    # when x was symbolic; it now converts x to explicit form like the
    # MatrixBase rule does.
    M = MatrixSymbol("M", 2, 2)
    arr = ImmutableDenseNDimArray([[M[0, 0], 0], [0, 0]])
    res = array_derive(arr, M)
    assert ImmutableDenseNDimArray(res) == \
        ImmutableDenseNDimArray(array_derive(arr.tomatrix(), M))
    assert ImmutableDenseNDimArray(res) == derive_by_array(arr, M.as_explicit())
    # constant arrays give a ZeroArray instead of a stuck Derivative:
    assert array_derive(ImmutableDenseNDimArray([[1, 2], [3, 4]]), M) == ZeroArray(2, 2, 2, 2)
    # ArraySymbol x:
    v = ArraySymbol("v", (2,))
    arr = ImmutableDenseNDimArray([v[0], v[1]**2])
    assert ImmutableDenseNDimArray(array_derive(arr, v)) == \
        derive_by_array(arr, v.as_explicit())


def test_array_derive_power_of_array_element():
    A = ArraySymbol("A", (3,))
    expr = ArrayElement(A, (1,))**2
    assert array_derive(expr, A).as_explicit() == Array([
        0, 2*A[1], 0
    ])
    # Constant base, variable exponent
    expr = 2**A[1]
    assert array_derive(expr, A).as_explicit() == Array([
        0, 2**A[1]*log(2), 0
    ])
    # Both base and exponent depend on A
    expr = A[1]**A[2]
    expected = Array([
        0,
        A[1]**A[2]*A[2]/A[1],
        A[1]**A[2]*log(A[1])
    ])
    assert array_derive(expr, A).as_explicit() == expected


def test_array_derive_independent_noncommutative_power():
    nc = symbols("nc", commutative=False)
    M = MatrixSymbol("M", 2, 2)
    assert array_derive(nc**2, M) == ZeroArray(2, 2)


def test_array_derive_dependent_noncommutative_power():
    nc = symbols("nc", commutative=False)
    M = MatrixSymbol("M", 2, 2)
    expr = (Trace(M) + nc)**2
    with pytest.raises(
        NotImplementedError,
        match="derivative of a power with a noncommutative base is not supported",
    ):
        array_derive(expr, M)


def _check_numeric(expr, wrt, replmap, numreplmap=None):
    # Compare the array derivative against entrywise differentiation of the
    # explicit form. ``replmap`` maps matrix symbols to explicit matrices;
    # ``numreplmap`` optionally substitutes numbers at the end (to keep the
    # simplification of expressions with matrix inverses cheap).
    if numreplmap is None:
        numreplmap = {}
    res = array_derive(expr, wrt)
    got = res.as_explicit().subs(replmap)
    got = ImmutableDenseNDimArray(got).applyfunc(lambda t: t.doit(deep=True))
    if isinstance(expr, MatrixExpr):
        ground = expr.as_explicit().subs(replmap)
    else:
        ground = expr.subs(replmap).doit(deep=True)
    expected = derive_by_array(ground, ImmutableDenseNDimArray(replmap[wrt]))
    got = got.subs(numreplmap)
    expected = expected.subs(numreplmap)
    diff = (got - expected).applyfunc(lambda t: t.doit(deep=True).simplify())
    assert diff == ImmutableDenseNDimArray.zeros(*expected.shape), expr


def _check_lifted_components(expr, variable, array, replmap, expected):
    # Compare a lifted expression against an independently
    # constructed explicit tensor.
    result = _lift_captured_coefficients_impl(
        expr, variable, array
    )
    assert get_shape(result) == expected.shape
    actual = ImmutableDenseNDimArray(
        result.xreplace(replmap).as_explicit()
    )
    assert actual.shape == expected.shape
    diff = (actual - expected).applyfunc(
        lambda t: t.doit(deep=True).simplify()
    )
    assert diff == ImmutableDenseNDimArray.zeros(
        *expected.shape
    ), expr

    return actual


def test_array_derive_matpow_negative_exponent():
    # The MatPow rule used to build a summation with an empty (hence zero)
    # summation range for negative exponents, so e.g. ``MatPow(X, -2)``
    # silently differentiated to zero:
    M = MatrixSymbol("M", 2, 2)
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    numrepl = dict(zip(symbols("m:4"), [3, 1, 2, 5]))  # invertible matrix
    for e in (-1, -2, -3, 2, 3):
        _check_numeric(MatPow(M, e), M, {M: Mexp}, numrepl)
    # MatPow(M, -1) has to agree with the Inverse rule:
    d1 = array_derive(MatPow(M, -1), M).as_explicit().subs(M, Mexp).subs(numrepl)
    d2 = array_derive(Inverse(M), M).as_explicit().subs(M, Mexp).subs(numrepl)
    diff = (ImmutableDenseNDimArray(d1) - ImmutableDenseNDimArray(d2)
            ).applyfunc(lambda t: t.doit().simplify())
    assert diff == ImmutableDenseNDimArray.zeros(2, 2, 2, 2)
    # products of inverses auto-canonicalize to negative powers:
    _check_numeric((Inverse(M)*Inverse(M)).doit(), M, {M: Mexp}, numrepl)
    # a zeroth power is the identity matrix, a constant:
    assert array_derive(MatPow(M, 0), M) == ZeroArray(2, 2, 2, 2)


def test_array_derive_function_of_matrix_scalar():
    # Scalar functions wrapping matrix scalars (e.g. traces) used to raise
    # NotImplementedError: ``Trace`` is not a ``MatrixExpr``, so the function
    # rule recursed into the generic ``Expr`` fallback.
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    Nexp = ImmutableMatrix(2, 2, symbols("n:4"))
    repl = {M: Mexp, N: Nexp}
    numrepl = dict(zip(symbols("m:4"), [3, 1, 2, 5]))
    _check_numeric(Trace(M), M, repl)
    _check_numeric(Trace(Inverse(M)), M, repl, numrepl)
    _check_numeric(sin(Trace(M)), M, repl)
    _check_numeric(exp(Trace(M*N)), M, repl)
    _check_numeric(log(Trace(M.T*M)), M, repl)
    _check_numeric(sin(Trace(M))*cos(Trace(N*M)), M, repl)
    _check_numeric(exp(Trace(M))*Trace(M*N), M, repl)
    # multi-argument functions use the full chain rule:
    _check_numeric(atan2(Trace(M), Trace(M*M)), M, repl)
    # a function of a constant scalar has a zero derivative:
    assert array_derive(sin(Trace(N)), M) == ZeroArray(2, 2)


def test_array_derive_diag_matrix():
    # DiagMatrix used to raise NotImplementedError because it is left
    # unchanged by convert_matrix_to_array and no dedicated rule existed.
    A2 = MatrixSymbol("A", 2, 2)
    B2 = MatrixSymbol("B", 2, 2)
    v = MatrixSymbol("v", 2, 1)
    vexp = ImmutableMatrix(2, 1, symbols("v:2"))
    Aexp = ImmutableMatrix(2, 2, symbols("a:4"))
    Bexp = ImmutableMatrix(2, 2, symbols("b:4"))
    repl = {A2: Aexp, B2: Bexp, v: vexp}
    _check_numeric(DiagMatrix(v), v, repl)
    _check_numeric(DiagMatrix(v.T), v, repl)   # row vector
    _check_numeric(DiagMatrix(A2*v), v, repl)  # composite argument
    _check_numeric(A2*DiagMatrix(v)*B2, v, repl)
    # differentiation with respect to an unrelated matrix gives zero:
    assert array_derive(DiagMatrix(v), A2) == ZeroArray(2, 2, 2, 2)


def test_array_derive_diagonal_matrix():
    A2 = MatrixSymbol("A", 2, 2)
    M = MatrixSymbol("M", 2, 2)
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    Aexp = ImmutableMatrix(2, 2, symbols("a:4"))
    repl = {M: Mexp, A2: Aexp}
    _check_numeric(DiagonalMatrix(M), M, repl)
    _check_numeric(DiagonalMatrix(A2*M), M, repl)
    assert array_derive(DiagonalMatrix(M), A2) == ZeroArray(2, 2, 2, 2)


def test_array_derive_diagonal_matrix_symbolic_dimensions():
    m, n = symbols("m n", integer=True, positive=True)
    M = MatrixSymbol("M", m, n)
    result = array_derive(DiagonalMatrix(M), M)
    assert get_shape(result) == (m, n, m, n)


def test_array_derive_diagonal_matrix_rectangular_wide_or_tall():
    for rows, cols in ((2, 3), (3, 2)):
        M = MatrixSymbol("M", rows, cols)
        expr = DiagonalMatrix(M)
        actual = array_derive(expr, M)

        # d(D[i, j])/d(M[p, q]) = delta(i, j)*delta(i, p)*delta(j, q)
        expected = Array([
            [
                [
                    [
                        1 if p == i and q == j and i == j else 0
                        for j in range(cols)
                    ]
                    for i in range(rows)
                ]
                for q in range(cols)
            ]
            for p in range(rows)
        ])
        assert actual.as_explicit() == expected


def test_array_derive_diagonal_matrix_square():
    M = MatrixSymbol("M", 2, 2)
    expr = DiagonalMatrix(M)
    actual = array_derive(expr, M).as_explicit()

    # d(D[i, j])/d(M[p, q]) = delta(i, j)*delta(i, p)*delta(j, q)
    expected = Array([
        [
            [
                [
                    1 if p == i and q == j and i == j else 0
                    for j in range(2)
                ]
                for i in range(2)
            ]
            for q in range(2)
        ]
        for p in range(2)
    ])
    assert actual == expected


def test_array_derive_diagonal_matrix_zero_dimensions():
    for rows, cols in ((0, 3), (3, 0), (0, 0)):
        M = MatrixSymbol("M", rows, cols)
        result = array_derive(DiagonalMatrix(M), M)
        assert get_shape(result) == (rows, cols, rows, cols)
        assert result.as_explicit() == Array.zeros(rows, cols, rows, cols)


def test_array_derive_ndimarray_returns_result():
    # The NDimArray rule used to be missing its ``return``, so array_derive
    # silently gave ``None`` for any concrete Array.
    x = symbols("x")
    arr = Array([x, x**2, x**3])
    assert array_derive(arr, x) == derive_by_array(arr, x) == Array([1, 2*x, 3*x**2])


def test_array_derive_scalar_sums():
    M3 = MatrixSymbol("M3", 3, 3)
    assert array_derive(k + 1, M3) == ZeroArray(3, 3)
    assert array_derive(M3[0, 0] + k, M3) == MatrixUnit(3, 3, 0, 0)
    assert array_derive(M3[0, 0] + 2*M3[1, 2], M3).as_explicit() == \
        Matrix([[1, 0, 0], [0, 0, 2], [0, 0, 0]])
    assert (Trace(M3) + k).diff(M3) == Identity(3)


def test_array_applyfunc_derivative_keeps_function_argument():
    # https://github.com/sympy/sympy/issues/30902 (item 2)
    A2 = ArraySymbol("A2", (2, 2))
    d = Dummy("d")
    cg = ArrayElementwiseApplyFunc(Lambda(d, exp(d + 1)), A2)
    res = array_derive(cg, A2).as_explicit()
    assert res[0, 0, 0, 0] == exp(A2[0, 0] + 1)
    assert res[1, 1, 1, 1] == exp(A2[1, 1] + 1)
    assert res[0, 0, 1, 1] == 0


def test_array_derive_array_elementwise_apply_func_captured_array_element():
    d = symbols("d")
    A = ArraySymbol("A", (2, 3))
    expr = ArrayElementwiseApplyFunc(Lambda(d, d**2 * A[0, 0]), A)
    derivative = array_derive(expr, A)
    assert derivative.shape == A.shape + expr.shape

    actual = derivative.as_explicit()

    # Differentiation coordinates (p, q) precede
    # output coordinates (i, j).
    expected = Array([
        [
            [
                [
                    2*A[i, j]*A[0, 0] * (1 if i == p and j == q else 0)
                    + A[i, j]**2 * (1 if p == 0 and q == 0 else 0)
                    for j in range(3)
                ]
                for i in range(2)
            ]
            for q in range(3)
        ]
        for p in range(2)
    ])
    assert actual == expected

    # Explicitly distinguish differentiation and output axes.
    assert actual[0, 0, 1, 2] == A[1, 2]**2
    assert actual[1, 2, 0, 0] == 0


def test_array_applyfunc_captured_matmul_one_lifted_factor():
    M = MatrixSymbol("M", 2, 2)
    A = MatrixSymbol("A", 2, 2)
    B = MatrixSymbol("B", 2, 2)
    C = MatrixSymbol("C", 2, 2)
    W = MatrixSymbol("W", 2, 2)
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    expr = M.applyfunc(lambda z: Trace((z*A + M)*(z*B + C)*W))
    Aexp = ImmutableMatrix(2, 2, symbols("a:4"))
    Bexp = ImmutableMatrix(2, 2, symbols("b:4"))
    Cexp = ImmutableMatrix(2, 2, symbols("c:4"))
    Wexp = ImmutableMatrix(2, 2, symbols("w:4"))
    replmap = {
        M: Mexp,
        A: Aexp,
        B: Bexp,
        C: Cexp,
        W: Wexp,
    }
    _check_numeric(expr, M, replmap)


def test_array_applyfunc_captured_matmul_two_lifted_factors():
    M = MatrixSymbol("M", 2, 2)
    A = MatrixSymbol("A", 2, 2)
    B = MatrixSymbol("B", 2, 2)
    C = MatrixSymbol("C", 2, 2)
    D = MatrixSymbol("D", 2, 2)
    E = MatrixSymbol("E", 2, 2)
    W = MatrixSymbol("W", 2, 2)
    q = symbols("q")
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    expr = M.applyfunc(lambda z: q*z*Trace((z*A + M)*(z*B + C)*(z*D + E)*W))
    Aexp = ImmutableMatrix(2, 2, symbols("a:4"))
    Bexp = ImmutableMatrix(2, 2, symbols("b:4"))
    Cexp = ImmutableMatrix(2, 2, symbols("c:4"))
    Dexp = ImmutableMatrix(2, 2, symbols("d:4"))
    Eexp = ImmutableMatrix(2, 2, symbols("e:4"))
    Wexp = ImmutableMatrix(2, 2, symbols("w:4"))
    replmap = {
        M: Mexp,
        A: Aexp,
        B: Bexp,
        C: Cexp,
        D: Dexp,
        E: Eexp,
        W: Wexp,
    }
    _check_numeric(expr, M, replmap)


def test_array_applyfunc_captured_matmul_three_lifted_factors():
    M = MatrixSymbol("M", 2, 2)
    A = MatrixSymbol("A", 2, 2)
    B = MatrixSymbol("B", 2, 2)
    C = MatrixSymbol("C", 2, 2)
    D = MatrixSymbol("D", 2, 2)
    E = MatrixSymbol("E", 2, 2)
    F = MatrixSymbol("F", 2, 2)
    G = MatrixSymbol("G", 2, 2)
    W = MatrixSymbol("W", 2, 2)
    q = symbols("q")
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    expr = M.applyfunc(lambda z: q*Trace((z*A + M)*(z*B + C)*(z*D + E)*(z*F + G)*W))
    Aexp = ImmutableMatrix(2, 2, symbols("a:4"))
    Bexp = ImmutableMatrix(2, 2, symbols("b:4"))
    Cexp = ImmutableMatrix(2, 2, symbols("c:4"))
    Dexp = ImmutableMatrix(2, 2, symbols("d:4"))
    Eexp = ImmutableMatrix(2, 2, symbols("e:4"))
    Fexp = ImmutableMatrix(2, 2, symbols("f:4"))
    Gexp = ImmutableMatrix(2, 2, symbols("g:4"))
    Wexp = ImmutableMatrix(2, 2, symbols("w:4"))
    replmap = {
        M: Mexp,
        A: Aexp,
        B: Bexp,
        C: Cexp,
        D: Dexp,
        E: Eexp,
        F: Fexp,
        G: Gexp,
        W: Wexp,
    }
    _check_numeric(expr, M, replmap)


def test_array_applyfunc_captured_matrix_element_chain_rule():
    M = MatrixSymbol("M", 2, 2)
    Mexp = ImmutableMatrix(2, 2, symbols("m:4"))
    expr = M.applyfunc(
        lambda z: z**2 * M[0, 0]
    )
    _check_numeric(expr, M, {M: Mexp})


def test_lift_captured_coefficients_contraction_rank_zero_array():
    d = Dummy("d")
    A = ArraySymbol("A", ())
    B = ArraySymbol("B", (2,))
    C = ArraySymbol("C", (2,))
    expr = ArrayContraction(ArrayTensorProduct(d, B, C), (0, 1))
    result = _lift_captured_coefficients_impl(expr, d, A)
    lifted_scalar = ArrayElementwiseApplyFunc(Lambda(d, d), A)
    expected = ArrayContraction(
        ArrayTensorProduct(lifted_scalar, B, C), (0, 1)
    )
    assert result == expected
    assert result != expr
    assert get_shape(result) == ()


def test_lift_captured_coefficients_diagonal_rank_zero_array():
    d = Dummy("d")
    A = ArraySymbol("A", ())
    B = ArraySymbol("B", (2,))
    C = ArraySymbol("C", (2,))
    expr = ArrayDiagonal(ArrayTensorProduct(d, B, C), (0, 1))
    result = _lift_captured_coefficients_impl(expr, d, A)
    lifted_scalar = ArrayElementwiseApplyFunc(Lambda(d, d), A)
    expected = ArrayDiagonal(
        ArrayTensorProduct(lifted_scalar, B, C), (0, 1)
    )
    assert result == expected
    assert result != expr
    assert get_shape(result) == (2,)


def test_lift_captured_coefficients_reshape():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 3))
    B = ArraySymbol("B", (2, 3))
    expr = Reshape(ArrayTensorProduct(d, B), (6,))
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert expr.shape == (6,)
    assert result.shape == (2, 3, 6)
    expected = ArrayTensorProduct(
        ArrayElementwiseApplyFunc(Lambda(x, x), A),
        B
    )
    assert result == Reshape(expected, (2, 3, 6))


def test_lift_captured_coefficients_permute_dims():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 3))
    B = ArraySymbol("B", (2, 3))
    expr = PermuteDims(
        ArrayTensorProduct(d, B),
        Permutation([1, 0])
    )
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert expr.shape == (3, 2)
    assert result.shape == (2, 3, 3, 2)
    expected = PermuteDims(
        ArrayTensorProduct(
            ArrayElementwiseApplyFunc(Lambda(x, x), A),
            B
        ),
        Permutation([0, 1, 3, 2])
    )
    assert result == expected


def test_lift_captured_component_structured_fallback():
    d = Dummy("d", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    U = Array([[0, 1], [2, 3]])
    concrete_m = ImmutableMatrix([[2, 3], [5, 7]])
    concrete_n = ImmutableMatrix([[11, 13], [17, 19]])
    original_helper = arrayexpr_derivatives._lift_dependent_scalar
    calls = []

    def recording_helper(expr, variable, array):
        calls.append(expr)
        return original_helper(expr, variable, array)

    for parent, nested in (
        (M**d, False),
        (M**d + N, True),
    ):
        component = MatrixElement(parent, 0, 1)
        expected = Array([
            [
                (concrete_m**U[i, j])[0, 1]
                + (concrete_n[0, 1] if nested else 0)
                for j in range(2)
            ]
            for i in range(2)
        ])
        for lift in (
            _lift_captured_coefficients_impl,
            _lift_captured_coefficients,
        ):
            calls.clear()

            with patch.object(
                arrayexpr_derivatives,
                "_lift_dependent_scalar",
                recording_helper,
            ):
                result = lift(component, d, U)

            assert calls == [component]
            assert get_shape(result) == U.shape
            assert d not in result.free_symbols
            assert isinstance(result, ArrayElementwiseApplyFunc)
            actual = result.xreplace({
                M: concrete_m,
                N: concrete_n,
            }).as_explicit()

            assert Array(actual).applyfunc(
                lambda t: t.doit().simplify()
            ) == expected


def test_lift_captured_component_exception_discrimination():
    d = Dummy("d", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    U = Array([0, 1, 2])
    coefficient = d**2 + 1
    direct = MatMul(coefficient, M, evaluate=False)
    addition = MatAdd(direct, N, evaluate=False)
    nested = MatMul(addition, M, evaluate=False)
    unsupported = (
        arrayexpr_derivatives._UnsupportedStructuredLifting
    )
    original_helper = (
        arrayexpr_derivatives._lift_dependent_scalar
    )
    for exception_type in (
        NotImplementedError,
        ValueError,
        TypeError,
        RuntimeError,
        AssertionError,
        unsupported,
    ):
        for parent in (direct, nested):
            component = MatrixElement(parent, 0, 1)
            for lift in (
                _lift_captured_coefficients_impl,
                _lift_captured_coefficients,
            ):
                calls = []
                injected = exception_type("Injected lifting failure")

                def controlled_helper(expr, variable, array):
                    calls.append(expr)

                    if expr == coefficient:
                        raise injected

                    return original_helper(expr, variable, array)

                with patch.object(
                    arrayexpr_derivatives,
                    "_lift_dependent_scalar",
                    controlled_helper,
                ):
                    if exception_type is unsupported:
                        result = lift(component, d, U)

                        assert calls == [coefficient, component]
                        assert get_shape(result) == U.shape
                        assert d not in result.free_symbols
                        assert isinstance(
                            result, ArrayElementwiseApplyFunc
                        )
                    else:
                        with pytest.raises(exception_type) as caught:
                            lift(component, d, U)

                        assert caught.value is injected
                        assert calls == [coefficient]


def test_lift_captured_component_safety_propagation():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    x = Symbol("x")
    f = Function("f")
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    original_helper = (
        arrayexpr_derivatives._lift_dependent_scalar
    )
    calls = []

    def recording_helper(expr, variable, array):
        calls.append(expr)
        return original_helper(expr, variable, array)

    cases = (
        (
            d + Sum(d, (d, 0, 1)),
            Array([0, 1, 2]),
            "conflicting bound variables",
        ),
        (
            Sum(d + k, (k, 0, 1)),
            Array([0, k, 2]),
            "conflicting bound variables",
        ),
        (
            Derivative(f(d, x), x, evaluate=False),
            Array([0, 1, 2]),
            "substitution-dependent unevaluated derivatives",
        ),
    )
    for coefficient, U, message in cases:
        direct = MatMul(coefficient, M, evaluate=False)
        addition = MatAdd(direct, N, evaluate=False)
        nested = MatMul(addition, M, evaluate=False)

        for parent in (direct, nested):
            component = MatrixElement(parent, 0, 1)

            assert component.has(coefficient)
            assert component.atoms(Sum) == coefficient.atoms(Sum)

            for lift in (
                _lift_captured_coefficients_impl,
                _lift_captured_coefficients,
            ):
                calls.clear()

                with patch.object(
                    arrayexpr_derivatives,
                    "_lift_dependent_scalar",
                    recording_helper,
                ):
                    with pytest.raises(
                        NotImplementedError,
                        match=message,
                    ) as caught:
                        lift(component, d, U)

                assert type(caught.value) is NotImplementedError
                assert calls == [coefficient]


def test_lift_captured_matrix_element():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    A = ArraySymbol("A", (2, 3))
    expr = MatrixElement(d*X, 0, 0)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3)
    expected = [
        [A[0, 0]*X[0, 0], A[0, 1]*X[0, 0], A[0, 2]*X[0, 0]],
        [A[1, 0]*X[0, 0], A[1, 1]*X[0, 0], A[1, 2]*X[0, 0]]
    ]
    assert result.as_explicit().tolist() == expected


def test_lift_captured_matrix_element_rectangular():
    d = Dummy("d")
    Y = MatrixSymbol("Y", 2, 3)
    A = ArraySymbol("A", (2, 3))
    expr = MatrixElement(d*Y, 1, 2)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3)
    expected = [
        [A[0, 0]*Y[1, 2], A[0, 1]*Y[1, 2], A[0, 2]*Y[1, 2]],
        [A[1, 0]*Y[1, 2], A[1, 1]*Y[1, 2], A[1, 2]*Y[1, 2]]
    ]
    assert result.as_explicit().tolist() == expected


def test_lift_captured_matrix_element_independent_parent():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 3)
    A = ArraySymbol("A", (2, 3))
    expr = MatrixElement(X, 1, 2)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert result is expr
    assert get_shape(result) == ()


def test_lift_captured_matrix_element_dependent_index():
    d = Dummy("d", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 2)
    U = Array([[0, 1], [1, 0]])
    concrete = ImmutableMatrix([[2, 3], [5, 7]])
    for parent, dependent in (
        (M, False),
        (d*M, True),
    ):
        expr = MatrixElement(parent, d, 1)
        expected = Array([
            [
                (U[i, j] if dependent else 1)
                * concrete[U[i, j], 1]
                for j in range(2)
            ]
            for i in range(2)
        ])
        for lift in (
            _lift_captured_coefficients_impl,
            _lift_captured_coefficients,
        ):
            result = lift(expr, d, U)

            assert get_shape(result) == U.shape
            assert d not in result.free_symbols
            assert isinstance(result, ArrayElementwiseApplyFunc)

            actual = result.xreplace({M: concrete}).as_explicit()
            assert Array(actual).applyfunc(
                lambda t: t.doit().simplify()
            ) == expected


def test_lift_captured_array_element():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 3))
    expr = ArrayElement(
        ArrayTensorProduct(d, A),
        (1, 2)
    )
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3)
    expected = [
        [A[0, 0]*A[1, 2], A[0, 1]*A[1, 2], A[0, 2]*A[1, 2]],
        [A[1, 0]*A[1, 2], A[1, 1]*A[1, 2], A[1, 2]**2]
    ]
    assert result.as_explicit().tolist() == expected


def test_lift_captured_array_element_dependent_index():
    d = Dummy("d", integer=True, nonnegative=True)
    A = ArraySymbol("A", (2, 2))
    U = Array([[0, 1], [1, 0]])
    concrete = Array([[2, 3], [5, 7]])

    def evaluate_component(expr):
        expr = expr.replace(
            lambda node: (
                isinstance(node, ArrayElement)
                and isinstance(node.name, ImmutableDenseNDimArray)
                and all(index.is_Integer for index in node.indices)
            ),
            lambda node: node.name[
                tuple(int(index) for index in node.indices)
            ],
        )
        return expr.doit().simplify()

    for parent, dependent in (
        (A, False),
        (ArrayTensorProduct(d, A), True),
    ):
        expr = ArrayElement(parent, (d, 1))
        expected = Array([
            [
                (U[i, j] if dependent else 1)
                * concrete[U[i, j], 1]
                for j in range(2)
            ]
            for i in range(2)
        ])
        for lift in (
            _lift_captured_coefficients_impl,
            _lift_captured_coefficients,
        ):
            result = lift(expr, d, U)

            assert get_shape(result) == U.shape
            assert d not in result.free_symbols
            assert isinstance(result, ArrayElementwiseApplyFunc)

            actual = result.xreplace({A: concrete}).as_explicit()
            assert Array(actual).applyfunc(
                evaluate_component
            ) == expected


def test_lift_captured_rank_1_array_element():
    d = Dummy("d")
    A = ArraySymbol("A", (2,))
    B = ArraySymbol("B", (2, 3))
    expr = ArrayElement(ArrayTensorProduct(d, B), (1, 2))
    lifted_parent = _lift_captured_coefficients_impl(
        expr.name, d, A
    )
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(lifted_parent) == (2, 2, 3)
    assert get_shape(result) == (2,)
    assert result.as_explicit().tolist() == [
        A[0]*B[1, 2],
        A[1]*B[1, 2]
    ]


def test_lift_captured_array_element_independent_parent():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 3))
    B = ArraySymbol("B", (3, 4))
    expr = ArrayElement(B, (1, 2))
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert result is expr
    assert get_shape(result) == ()


def test_lift_captured_coefficients_matmul_rank_zero_array():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    Y = MatrixSymbol("Y", 2, 2)
    A = ArraySymbol("A", ())
    expr = MatMul(d*Identity(2) + X, Y)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 2)
    X_value = ImmutableMatrix([[1, 2], [3, 4]])
    Y_value = ImmutableMatrix([[2, 0], [1, 3]])
    A_value = Integer(2)
    actual = result.xreplace({
        X: X_value,
        Y: Y_value,
        A: A_value,
    }).doit().as_explicit()
    expected = Array(((A_value*ImmutableMatrix.eye(2) + X_value)*Y_value).tolist())
    assert actual == expected


def test_lift_captured_coefficients_matmul_positive_rank_array():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    Y = MatrixSymbol("Y", 2, 2)
    A = ArraySymbol("A", (2, 3))
    expr = MatMul(d*Identity(2) + X, Y)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3, 2, 2)
    X_value = ImmutableMatrix([[1, 2], [3, 4]])
    Y_value = ImmutableMatrix([[2, 0], [1, 3]])
    A_value = Array([
        [1, 2, 3],
        [4, 5, 6],
    ])
    actual = result.xreplace({
        X: X_value,
        Y: Y_value,
        A: A_value,
    }).doit().as_explicit()
    expected = Array([
        [
            ((A_value[i, j]*ImmutableMatrix.eye(2) + X_value)*Y_value).tolist()
            for j in range(3)
        ]
        for i in range(2)
    ])
    assert actual == expected


def test_lift_captured_coefficients_nested_matmul():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    Y = MatrixSymbol("Y", 2, 2)
    Z = MatrixSymbol("Z", 2, 2)
    A = ArraySymbol("A", (2, 3))
    inner = MatMul(d*Identity(2) + X, Y, evaluate=False)
    expr = MatMul(inner, Z, evaluate=False)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3, 2, 2)
    X_value = ImmutableMatrix([[1, 2], [3, 4]])
    Y_value = ImmutableMatrix([[2, 0], [1, 3]])
    Z_value = ImmutableMatrix([[1, 1], [0, 2]])
    A_value = Array([
        [1, 2, 3],
        [4, 5, 6],
    ])
    actual = result.xreplace({
        X: X_value,
        Y: Y_value,
        Z: Z_value,
        A: A_value,
    }).doit().as_explicit()
    expected = Array([
        [
            ((A_value[i, j]*ImmutableMatrix.eye(2) + X_value)
            * Y_value * Z_value).tolist()
            for j in range(3)
        ]
        for i in range(2)
    ])
    assert actual == expected


def test_lift_captured_coefficients_matmul_two_dependent_factors():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    Y = MatrixSymbol("Y", 2, 2)
    A = ArraySymbol("A", (2, 3))
    left = d*Identity(2) + X
    right = d*Identity(2) + Y
    expr = MatMul(left, right, evaluate=False)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3, 2, 2)
    X_value = ImmutableMatrix([[1, 2], [3, 4]])
    Y_value = ImmutableMatrix([[2, 0], [1, 3]])
    A_value = Array([
        [1, 2, 3],
        [4, 5, 6],
    ])
    actual = result.xreplace({
        X: X_value,
        Y: Y_value,
        A: A_value,
    }).doit().as_explicit()
    expected = Array([
        [
            ((A_value[i, j]*ImmutableMatrix.eye(2) + X_value)
             * (A_value[i, j]*ImmutableMatrix.eye(2) + Y_value)).tolist()
            for j in range(3)
        ]
        for i in range(2)
    ])
    assert actual == expected


def test_lift_captured_coefficients_matmul_three_dependent_factors():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    Y = MatrixSymbol("Y", 2, 2)
    Z = MatrixSymbol("Z", 2, 2)
    A = ArraySymbol("A", (2, 3))

    left = d*Identity(2) + X
    middle = d*Identity(2) + Y
    right = d*Identity(2) + Z
    expr = MatMul(left, middle, right, evaluate=False)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3, 2, 2)
    X_value = ImmutableMatrix([[1, 2], [3, 4]])
    Y_value = ImmutableMatrix([[2, 0], [1, 3]])
    Z_value = ImmutableMatrix([[1, 1], [0, 2]])
    A_value = Array([
        [1, 2, 3],
        [4, 5, 6],
    ])
    actual = result.xreplace({
        X: X_value,
        Y: Y_value,
        Z: Z_value,
        A: A_value,
    }).doit().as_explicit()
    expected = Array([
        [
            ((A_value[i, j]*ImmutableMatrix.eye(2) + X_value)
             * (A_value[i, j]*ImmutableMatrix.eye(2) + Y_value)
             * (A_value[i, j]*ImmutableMatrix.eye(2) + Z_value)).tolist()
            for j in range(3)
        ]
        for i in range(2)
    ])
    assert actual == expected


def test_lift_captured_coefficients_matmul_scalar_coefficient():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    Y = MatrixSymbol("Y", 2, 2)
    A = ArraySymbol("A", (2, 3))
    expr = MatMul(d**2, d*Identity(2) + X, Y, evaluate=False)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3, 2, 2)
    X_value = ImmutableMatrix([[1, 2], [3, 4]])
    Y_value = ImmutableMatrix([[2, 0], [1, 3]])
    A_value = Array([
        [1, 2, 3],
        [4, 5, 6],
    ])
    actual = result.xreplace({
        X: X_value,
        Y: Y_value,
        A: A_value,
    }).doit().as_explicit()
    expected = Array([
        [
            (A_value[i, j]**2
             * (A_value[i, j]*ImmutableMatrix.eye(2) + X_value)
             * Y_value).tolist()
            for j in range(3)
        ]
        for i in range(2)
    ])
    assert actual == expected


def test_lift_captured_coefficients_matmul_single_matrix_factor():
    d = Dummy("d")
    X = MatrixSymbol("X", 2, 2)
    A = ArraySymbol("A", (2, 3))
    expr = MatMul(d**2, X, evaluate=False)
    result = _lift_captured_coefficients_impl(expr, d, A)
    assert get_shape(result) == (2, 3, 2, 2)
    X_value = ImmutableMatrix([[1, 2], [3, 4]])
    A_value = Array([
        [1, 2, 3],
        [4, 5, 6],
    ])
    actual = result.xreplace({
        X: X_value,
        A: A_value,
    }).doit().as_explicit()
    expected = Array([
        [
            (A_value[i, j]**2 * X_value).tolist()
            for j in range(3)
        ]
        for i in range(2)
    ])
    assert actual == expected


def test_lift_contraction_of_dependent_sum():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 3, 3))
    B = ArraySymbol("B", (2, 3, 3))
    U = ArraySymbol("U", (3,))
    a = Array(range(1, 19), (2, 3, 3))
    b = Array(range(19, 37), (2, 3, 3))
    u = Array([0, 1, 2])
    operand = ArrayAdd(
        ArrayTensorProduct(d, A),
        ArrayTensorProduct(d**2, B),
    )
    expr = ArrayContraction(operand, (1, 2))
    expected = Array([
        [
            sum(
                v*a[i, j, j] + v**2*b[i, j, j]
                for j in range(3)
            )
            for i in range(2)
        ]
        for v in u
    ])
    _check_lifted_components(
        expr, d, U,
        {A: a, B: b, U: u},
        expected,
    )
    result = _lift_captured_coefficients_impl(expr, d, U)
    assert get_shape(result) == (3, 2)
    assert d not in result.free_symbols


def test_lift_matmul_nonconflicting_bound_variables():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 3)
    N = MatrixSymbol("N", 3, 2)
    M_value = ImmutableMatrix([
        [1, 2, 3],
        [4, 5, 6],
    ])
    N_value = ImmutableMatrix([
        [1, 2],
        [3, 4],
        [5, 6],
    ])
    U = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    P = M_value * N_value
    replmap = {M: M_value, N: N_value}
    cases = [
        (d**2 + 1, lambda u: u**2 + 1),
        (Sum(d + k, (k, 0, 1)), lambda u: 2*u + 1),
    ]
    for coefficient, oracle in cases:
        expr = MatMul(coefficient, M, N)
        expected = Array([
            [
                (oracle(U[p, q]) * P).tolist()
                for q in range(3)
            ]
            for p in range(2)
        ])
        _check_lifted_components(
            expr, d, U, replmap, expected
        )


def test_lift_matmul_conflicting_bound_variables():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 3)
    N = MatrixSymbol("N", 3, 2)
    U_numeric = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    U_symbolic = Array([
        [0, 1, k],
        [3, 4, 5],
    ])
    # The substitution variable is also locally bound.
    expr = MatMul(d + Sum(d, (d, 0, 1)), M, N)
    with pytest.raises(
        NotImplementedError,
        match="conflicting bound variables"
    ):
        _lift_captured_coefficients_impl(
            expr, d, U_numeric
        )
    # A bound variable conflicts with a free symbol
    # in the substitution array.
    expr = MatMul(Sum(d + k, (k, 0, 1)), M, N)
    with pytest.raises(
        NotImplementedError,
        match="conflicting bound variables"
    ):
        _lift_captured_coefficients_impl(
            expr, d, U_symbolic
        )


def test_lift_matmul_binding_independence():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    k_distinct = Dummy("k", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 3)
    N = MatrixSymbol("N", 3, 2)
    M_value = ImmutableMatrix([
        [1, 2, 3],
        [4, 5, 6],
    ])
    N_value = ImmutableMatrix([
        [1, 2],
        [3, 4],
        [5, 6],
    ])
    U_numeric = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    U_symbolic = Array([
        [0, 1, k],
        [3, 4, 5],
    ])
    P = M_value * N_value
    replmap = {M: M_value, N: N_value}

    # An independent coefficient requires no substitution,
    # even when it contains a conflicting binding declaration.
    expr = MatMul(Sum(d, (d, 0, 1)), M, N)
    assert d not in expr.free_symbols

    # Internal lifting preserves an unchanged independent product.
    internal = _lift_captured_coefficients_impl(
        expr, d, U_numeric
    )
    assert internal == expr
    assert get_shape(internal) == (2, 2)

    # External lifting supplies the required broadcasting,
    # with the original matrix axes preceding substitution axes.
    external = _lift_captured_coefficients(
        expr, d, U_numeric
    )
    expected = Array([
        [
            [
                [P[i, j] for q in range(3)]
                for p in range(2)
            ]
            for j in range(2)
        ]
        for i in range(2)
    ])
    assert get_shape(external) == expected.shape
    actual = ImmutableDenseNDimArray(
        external.xreplace(replmap).as_explicit()
    )
    assert actual.shape == expected.shape
    diff = (actual - expected).applyfunc(
        lambda t: t.doit(deep=True).simplify()
    )
    assert diff == ImmutableDenseNDimArray.zeros(
        *expected.shape
    )

    # Distinct Dummies with the same name must not conflict.
    assert k != k_distinct
    expr = MatMul(
        Sum(d + k_distinct, (k_distinct, 0, 1)),
        M, N
    )
    expected = Array([
        [
            ((2*U_symbolic[p, q] + 1) * P).tolist()
            for q in range(3)
        ]
        for p in range(2)
    ])
    actual = _check_lifted_components(
        expr, d, U_symbolic, replmap, expected
    )
    symbolic_block = ImmutableMatrix(
        2, 2,
        lambda i, j: actual[0, 2, i, j].doit().simplify()
    )
    assert symbolic_block.free_symbols == {k}


def test_lift_matmul_rectangular_right_participation():
    d = Dummy("d")
    L = MatrixSymbol("L", 2, 3)
    R = MatrixSymbol("R", 3, 4)
    Q = MatrixSymbol("Q", 3, 4)
    U = ArraySymbol("U", (2, 3))
    concrete_l = ImmutableMatrix([
        [1, 2, 3],
        [4, 5, 6],
    ])
    concrete_r = ImmutableMatrix([
        [2, 3, 5, 7],
        [11, 13, 17, 19],
        [23, 29, 31, 37],
    ])
    concrete_q = ImmutableMatrix([
        [1, 0, 2, 1],
        [0, 3, 1, 2],
        [2, 1, 0, 3],
    ])
    concrete_u = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    expr = MatMul(L, R + d*Q, evaluate=False)
    replacements = {
        L: concrete_l,
        R: concrete_r,
        Q: concrete_q,
        U: concrete_u,
    }
    expected = Array([
        [
            (
                concrete_l
                * (concrete_r + concrete_u[p, q]*concrete_q)
            ).tolist()
            for q in range(3)
        ]
        for p in range(2)
    ])

    _check_lifted_components(
        expr, d, U, replacements, expected
    )
    external = _lift_captured_coefficients(expr, d, U)
    assert get_shape(external) == (2, 4, 2, 3)
    assert d not in external.free_symbols

    expected_external = Array([
        [
            [
                [
                    expected[p, q, i, j]
                    for q in range(3)
                ]
                for p in range(2)
            ]
            for j in range(4)
        ]
        for i in range(2)
    ])
    actual = ImmutableDenseNDimArray(
        external.xreplace(replacements).as_explicit()
    )
    difference = (actual - expected_external).applyfunc(
        lambda t: t.doit(deep=True).simplify()
    )
    assert difference == ImmutableDenseNDimArray.zeros(
        2, 4, 2, 3
    )


def test_lift_matrix_product_broadcasting_boundary():
    d = Dummy("d")
    L = MatrixSymbol("L", 2, 3)
    M = MatrixSymbol("M", 3, 4)
    Q = MatrixSymbol("Q", 3, 4)
    R = MatrixSymbol("R", 4, 5)
    U = ArraySymbol("U", (2, 3))
    original_multiply = (
        arrayexpr_derivatives._multiply_participating_matrices
    )
    calls = []

    def recording_multiply(
        left, left_participates,
        right, right_participates,
        array_rank,
    ):
        calls.append((
            left, left_participates,
            right, right_participates,
            array_rank,
        ))

        return original_multiply(
            left, left_participates,
            right, right_participates,
            array_rank,
        )

    independent = MatMul(L, M, R, evaluate=False)

    with patch.object(
        arrayexpr_derivatives,
        "_multiply_participating_matrices",
        recording_multiply,
    ):
        result = _lift_matrix_product(
            independent, d, U
        )
    assert result is independent
    assert calls == []

    external = _lift_captured_coefficients(
        independent, d, U
    )
    assert get_shape(external) == (2, 5, 2, 3)

    ones = ArrayElementwiseApplyFunc(
        Lambda(d, 1), U
    )
    assert external == _permute_dims(
        ArrayTensorProduct(ones, independent),
        (2, 3, 0, 1),
    )

    middle = MatAdd(
        M,
        MatMul(d, Q, evaluate=False),
        evaluate=False,
    )
    dependent = MatMul(
        L, middle, R, evaluate=False
    )

    calls.clear()

    with patch.object(
        arrayexpr_derivatives,
        "_multiply_participating_matrices",
        recording_multiply,
    ):
        result = _lift_matrix_product(
            dependent, d, U
        )
    assert len(calls) == 2

    left, lp, right, rp, rank = calls[0]
    assert left is L
    assert lp is False
    assert get_shape(right) == (2, 3, 3, 4)
    assert rp is True
    assert rank == 2

    left, lp, right, rp, rank = calls[1]
    assert get_shape(left) == (2, 3, 2, 4)
    assert lp is True
    assert right is R
    assert rp is False
    assert rank == 2
    assert get_shape(result) == (2, 3, 2, 5)
    assert d not in result.free_symbols


def test_lift_tensor_product_of_dependent_sums():
    d = Dummy("d")
    A = ArraySymbol("A", (2,))
    B = ArraySymbol("B", (2,))
    C = ArraySymbol("C", (3,))
    D = ArraySymbol("D", (3,))
    U = ArraySymbol("U", (3,))
    a = Array([2, 3])
    b = Array([5, 7])
    c = Array([11, 13, 17])
    e = Array([19, 23, 29])
    u = Array([0, 1, 2])
    left = ArrayAdd(
        ArrayTensorProduct(d, A),
        ArrayTensorProduct(d**2, B),
    )
    right = ArrayAdd(
        C,
        ArrayTensorProduct(d, D),
    )
    expr = ArrayTensorProduct(left, right)
    expected = Array([
        [
            [
                (v*a[i] + v**2*b[i])
                * (c[j] + v*e[j])
                for j in range(3)
            ]
            for i in range(2)
        ]
        for v in u
    ])
    _check_lifted_components(
        expr, d, U,
        {A: a, B: b, C: c, D: e, U: u},
        expected,
    )
    result = _lift_captured_coefficients_impl(expr, d, U)
    assert get_shape(result) == (3, 2, 3)
    assert d not in result.free_symbols


def test_lift_tensor_product_nonconflicting_bound_variables():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    A = ArraySymbol("A", (2, 2))
    B = ArraySymbol("B", (3,))
    A_value = Array([
        [2, 3],
        [5, 7],
    ])
    B_value = Array([11, 13, 17])
    U = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    replmap = {A: A_value, B: B_value}
    cases = [
        (d**2 + 1, lambda u: u**2 + 1),
        (Sum(d + k, (k, 0, 1)), lambda u: 2*u + 1),
    ]
    for coefficient, oracle in cases:
        expr = ArrayTensorProduct(coefficient, A, B)
        expected = Array([
            oracle(U[p, q]) * A_value[i, j] * B_value[ell]
            for p in range(2)
            for q in range(3)
            for i in range(2)
            for j in range(2)
            for ell in range(3)
        ], (2, 3, 2, 2, 3))
        _check_lifted_components(
            expr, d, U, replmap, expected
        )


def test_lift_tensor_product_conflicting_bound_variables():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    A = ArraySymbol("A", (2, 2))
    B = ArraySymbol("B", (3,))
    U_numeric = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    U_symbolic = Array([
        [0, 1, k],
        [3, 4, 5],
    ])
    # The substitution variable is also locally bound.
    expr = ArrayTensorProduct(
        d + Sum(d, (d, 0, 1)),
        A, B
    )
    with pytest.raises(
        NotImplementedError,
        match="conflicting bound variables"
    ):
        _lift_captured_coefficients_impl(
            expr, d, U_numeric
        )
    # A bound variable conflicts with a free symbol
    # in the substitution array.
    expr = ArrayTensorProduct(
        Sum(d + k, (k, 0, 1)),
        A, B
    )
    with pytest.raises(
        NotImplementedError,
        match="conflicting bound variables"
    ):
        _lift_captured_coefficients_impl(
            expr, d, U_symbolic
        )


def test_lift_tensor_product_binding_independence():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    k_distinct = Dummy("k", integer=True, nonnegative=True)
    A = ArraySymbol("A", (2, 2))
    B = ArraySymbol("B", (3,))
    A_value = Array([
        [2, 3],
        [5, 7],
    ])
    B_value = Array([11, 13, 17])
    U_numeric = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    U_symbolic = Array([
        [0, 1, k],
        [3, 4, 5],
    ])
    replmap = {A: A_value, B: B_value}
    # An independent expression requires no substitution,
    # even when it contains a conflicting binding declaration.
    expr = ArrayTensorProduct(
        Sum(d, (d, 0, 1)),
        A, B
    )
    result = _lift_captured_coefficients_impl(
        expr, d, U_numeric
    )
    assert result is expr
    assert get_shape(result) == (2, 2, 3)
    expected = Array([
        A_value[i, j] * B_value[ell]
        for i in range(2)
        for j in range(2)
        for ell in range(3)
    ], (2, 2, 3))
    _check_lifted_components(
        expr, d, U_numeric, replmap, expected
    )
    # The wrapper broadcasts the independent expression
    # with the substitution axes following the original axes.
    result = _lift_captured_coefficients(
        expr, d, U_numeric
    )
    expected = Array([
        A_value[i, j] * B_value[ell]
        for i in range(2)
        for j in range(2)
        for ell in range(3)
        for p in range(2)
        for q in range(3)
    ], (2, 2, 3, 2, 3))
    assert get_shape(result) == expected.shape
    actual = ImmutableDenseNDimArray(
        result.xreplace(replmap).as_explicit()
    )
    assert actual.shape == expected.shape
    diff = (actual - expected).applyfunc(
        lambda t: t.doit(deep=True).simplify()
    )
    assert diff == ImmutableDenseNDimArray.zeros(
        *expected.shape
    )
    # Distinct Dummies with the same name must not conflict.
    assert k != k_distinct
    expr = ArrayTensorProduct(
        Sum(d + k_distinct, (k_distinct, 0, 1)),
        A, B
    )
    expected = Array([
        (2*U_symbolic[p, q] + 1)
        * A_value[i, j] * B_value[ell]
        for p in range(2)
        for q in range(3)
        for i in range(2)
        for j in range(2)
        for ell in range(3)
    ], (2, 3, 2, 2, 3))
    actual = _check_lifted_components(
        expr, d, U_symbolic, replmap, expected
    )
    symbolic_block = Array([
        actual[0, 2, i, j, ell].doit().simplify()
        for i in range(2)
        for j in range(2)
        for ell in range(3)
    ], (2, 2, 3))
    assert symbolic_block.free_symbols == {k}


def test_lift_tensor_product_binding_shared_axes():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    A = ArraySymbol("A", (2, 2))
    B = ArraySymbol("B", (3,))
    A_value = Array([
        [2, 3],
        [5, 7],
    ])
    B_value = Array([11, 13, 17])
    U = Array([
        [0, 1, 2],
        [3, 4, 5],
    ])
    replmap = {A: A_value, B: B_value}
    dependent_factor = ArrayTensorProduct(d, A)
    expr = ArrayTensorProduct(
        Sum(d + k, (k, 0, 1)),
        dependent_factor,
        B
    )
    # Preserve the nested factor so that two separate factors
    # contribute substitution axes requiring alignment.
    assert dependent_factor in expr.args
    expected = Array([
        U[p, q] * (2*U[p, q] + 1)
        * A_value[i, j] * B_value[ell]
        for p in range(2)
        for q in range(3)
        for i in range(2)
        for j in range(2)
        for ell in range(3)
    ], (2, 3, 2, 2, 3))
    _check_lifted_components(
        expr, d, U, replmap, expected
    )


def test_lift_tensor_product_rank_zero_structured_factors():
    d = Dummy("d")
    A = ArraySymbol("A", (2, 2))
    B = ArraySymbol("B", (2, 2))
    U = Array([0, 1, 2])
    concrete_a = Array([[2, 3], [5, 7]])
    concrete_b = Array([[11, 13], [17, 19]])
    R = ArrayContraction(A, (0, 1))
    S = ArrayContraction(
        ArrayTensorProduct(d, A), (0, 1)
    )
    assert get_shape(R) == ()
    assert get_shape(S) == ()
    assert not _is_plain_scalar(R)
    assert not _is_plain_scalar(S)
    assert _is_plain_scalar(d)

    replacements = {
        A: concrete_a,
        B: concrete_b,
    }
    cases = (
        (
            ArrayTensorProduct(R, B),
            False,
            lambda u: 9,
        ),
        (
            ArrayTensorProduct(S, B),
            True,
            lambda u: 9*u,
        ),
        (
            ArrayTensorProduct(d, R, B),
            True,
            lambda u: 9*u,
        ),
        (
            ArrayTensorProduct(R, S, B),
            True,
            lambda u: 81*u,
        ),
        (
            ArrayTensorProduct(S, S, B),
            True,
            lambda u: 81*u**2,
        ),
    )

    for expr, depends, coefficient in cases:
        internal = _lift_captured_coefficients_impl(
            expr, d, U
        )
        external = _lift_captured_coefficients(
            expr, d, U
        )
        expected_shape = (
            U.shape + B.shape if depends else B.shape
        )
        assert get_shape(internal) == expected_shape
        assert get_shape(external) == B.shape + U.shape
        assert d not in internal.free_symbols
        assert d not in external.free_symbols

        if not depends:
            assert internal == expr
        internal = internal.xreplace(replacements)
        external = external.xreplace(replacements)
        for p in range(3):
            for i in range(2):
                for j in range(2):
                    expected = (
                        coefficient(U[p]) * concrete_b[i, j]
                    )
                    internal_indices = (
                        (p, i, j) if depends else (i, j)
                    )
                    actual_internal = _select_component(
                        internal, internal_indices
                    )
                    actual_external = _select_component(
                        external, (i, j, p)
                    )
                    assert (
                        actual_internal - expected
                    ).doit().simplify() == 0

                    assert (
                        actual_external - expected
                    ).doit().simplify() == 0


def test_lift_unsupported_structured_expression():
    d = Dummy("d", integer=True, nonnegative=True)
    M = MatrixSymbol("M", 2, 2)
    N = MatrixSymbol("N", 2, 2)
    U = Array([0, 1, 2])
    independent = MatPow(M, 2)
    assert _lift_captured_coefficients_impl(
        independent, d, U
    ) is independent
    dependent = d*M + N
    for expr in (
        MatPow(M, d),
        MatPow(dependent, 2),
        Transpose(dependent),
        Inverse(dependent),
    ):
        for lift in (
            _lift_captured_coefficients_impl,
            _lift_captured_coefficients,
        ):
            with pytest.raises(
                arrayexpr_derivatives._UnsupportedStructuredLifting,
                match="unsupported structured expressions",
            ):
                lift(expr, d, U)


def test_lift_metadata_conflicting_dimensions():
    d = Dummy("d", integer=True, nonnegative=True)
    U = ArraySymbol("U", (2, 3))
    expressions = (
        MatrixSymbol("M", d + 1, 2),
        ArraySymbol("A", (d + 1, 2)),
        ZeroMatrix(d + 1, 2),
        ZeroArray(d + 1, 2),
    )
    message = (
        "Captured-coefficient lifting with variable-dependent "
        "dimensional or index-range metadata is not supported."
    )
    for lift in (
        _lift_captured_coefficients_impl,
        _lift_captured_coefficients,
    ):
        for expr in expressions:
            with pytest.raises(NotImplementedError) as exc:
                lift(expr, d, U)

            assert str(exc.value) == message


def test_lift_metadata_hidden_conflicts():
    d = Dummy("d", integer=True, nonnegative=True)
    U = ArraySymbol("U", (2, 3))
    M = MatrixSymbol("M", d + 1, 2)
    A = ArraySymbol("A", (d + 1, 2))
    L = ArraySymbol("L", (2, d + 1))
    R = ArraySymbol("R", (d + 1, 3))
    matrix_component = MatrixElement(M, 0, 1)
    array_component = ArrayElement(A, (0, 1))
    contraction = ArrayContraction(
        ArrayTensorProduct(L, R),
        (1, 2),
    )
    assert get_shape(matrix_component) == ()
    assert get_shape(array_component) == ()
    assert get_shape(contraction) == (2, 3)
    message = (
        "Captured-coefficient lifting with variable-dependent "
        "dimensional or index-range metadata is not supported."
    )
    for lift in (
        _lift_captured_coefficients_impl,
        _lift_captured_coefficients,
    ):
        for expr in (
            matrix_component,
            array_component,
            contraction,
        ):
            with pytest.raises(NotImplementedError) as exc:
                lift(expr, d, U)
            assert str(exc.value) == message


def test_lift_metadata_conflicting_index_range():
    d = Dummy("d", integer=True, nonnegative=True)
    U = ArraySymbol("U", (2, 3))
    K = IndexedBase("K")
    J = IndexedBase("J", shape=(5,))
    i_dependent = Idx("i", (0, d))
    i_shifted = Idx("i", (d, d + 4))
    expressions = (
        K[i_dependent],
        K[i_shifted],
        J[i_dependent],
        J[i_shifted],
    )
    message = (
        "Captured-coefficient lifting with variable-dependent "
        "dimensional or index-range metadata is not supported."
    )
    for lift in (
        _lift_captured_coefficients_impl,
        _lift_captured_coefficients,
    ):
        for expr in expressions:
            with pytest.raises(NotImplementedError) as exc:
                lift(expr, d, U)

            assert str(exc.value) == message


def test_lift_metadata_validation_boundary(monkeypatch):
    d = Dummy("d", integer=True, nonnegative=True)
    U = ArraySymbol("U", (2, 3))
    A = ArraySymbol("A", (2, 3))
    B = ArraySymbol("B", (3, 2))
    expr = Reshape(
        PermuteDims(
            ArrayContraction(
                ArrayTensorProduct(d, A, B),
                (1, 2),
            ),
            [1, 0],
        ),
        (4,),
    )
    original_validator = (
        arrayexpr_derivatives._find_metadata_conflict
    )
    validation_calls = []

    def recording_validator(node, variable):
        validation_calls.append((node, variable))
        return original_validator(node, variable)

    monkeypatch.setattr(
        arrayexpr_derivatives,
        "_find_metadata_conflict",
        recording_validator,
    )
    internal = _lift_captured_coefficients_impl(
        expr, d, U
    )
    assert validation_calls == [(expr, d)]
    assert get_shape(internal) == (2, 3, 4)
    validation_calls.clear()
    outer = _lift_captured_coefficients(
        expr, d, U
    )
    assert validation_calls == [(expr, d)]
    assert get_shape(outer) == (4, 2, 3)
    assert outer == _permute_dims(
        internal, (2, 0, 1)
    )


def test_lift_metadata_rejection_before_recursion(monkeypatch):
    d = Dummy("d", integer=True, nonnegative=True)
    U = ArraySymbol("U", (2, 3))
    expr = ZeroMatrix(d + 1, 2)
    original_validator = (
        arrayexpr_derivatives._find_metadata_conflict
    )
    validation_calls = []

    def recording_validator(node, variable):
        validation_calls.append((node, variable))
        return original_validator(node, variable)

    def unexpected_recursion(*args, **kwargs):
        raise AssertionError(
            "Recursive lifting entered after metadata conflict."
        )

    monkeypatch.setattr(
        arrayexpr_derivatives,
        "_find_metadata_conflict",
        recording_validator,
    )
    monkeypatch.setattr(
        arrayexpr_derivatives,
        "_lift_captured_coefficients_recursive",
        unexpected_recursion,
    )
    message = (
        "Captured-coefficient lifting with variable-dependent "
        "dimensional or index-range metadata is not supported."
    )
    for lift in (
        _lift_captured_coefficients_impl,
        _lift_captured_coefficients,
    ):
        validation_calls.clear()
        with pytest.raises(NotImplementedError) as exc:
            lift(expr, d, U)
        assert str(exc.value) == message
        assert validation_calls == [(expr, d)]


def test_lift_metadata_substitution_array():
    d = Dummy("d", integer=True, nonnegative=True)
    A = ArraySymbol("A", (2, 3))
    U = ArraySymbol("U", (d + 1, 2))
    expr = ArrayTensorProduct(d**2 + 1, A)
    internal = _lift_captured_coefficients_impl(
        expr, d, U
    )
    outer = _lift_captured_coefficients(
        expr, d, U
    )
    assert get_shape(internal) == (d + 1, 2, 2, 3)
    assert get_shape(outer) == (2, 3, d + 1, 2)
    expected = (
        ArrayElement(U, (0, 1))**2 + 1
    ) * ArrayElement(A, (1, 2))
    internal_component = _select_component(
        internal, (0, 1, 1, 2)
    )
    outer_component = _select_component(
        outer, (1, 2, 0, 1)
    )
    assert internal_component == expected
    assert outer_component == expected


def test_multiply_participating_matrices_structure():
    names = (
        "ArrayTensorProduct",
        "ArrayDiagonal",
        "ArrayContraction",
        "_permute_dims",
    )
    originals = {
        name: getattr(arrayexpr_derivatives, name)
        for name in names
    }
    cases = (
        (0, False, False),
        (1, False, False),
        (1, True, False),
        (1, False, True),
        (1, True, True),
        (2, False, False),
        (2, True, False),
        (2, False, True),
        (2, True, True),
    )
    for rank, left_participates, right_participates in cases:
        substitution_shape = (2, 3)[:rank]
        left_shape = (
            substitution_shape + (2, 3)
            if left_participates else (2, 3)
        )

        right_shape = (
            substitution_shape + (3, 4)
            if right_participates else (3, 4)
        )
        left = ArraySymbol("L", left_shape)
        right = ArraySymbol("R", right_shape)
        trace = []

        def instrument(name):
            original = originals[name]

            def wrapper(*args, **kwargs):
                trace.append((name, args))
                return original(*args, **kwargs)

            return wrapper

        replacements = {
            name: instrument(name)
            for name in names
        }

        with patch.dict(
            vars(arrayexpr_derivatives), replacements
        ):
            result, participates = (
                _multiply_participating_matrices(
                    left, left_participates,
                    right, right_participates,
                    rank,
                )
            )

        expected_participation = (
            left_participates or right_participates
        )
        assert participates == expected_participation

        expected_shape = (
            substitution_shape + (2, 4)
            if expected_participation else (2, 4)
        )
        assert get_shape(result) == expected_shape

        operations = [name for name, _ in trace]
        assert trace[0] == (
            "ArrayTensorProduct", (left, right)
        )

        if rank and left_participates and right_participates:
            assert operations == [
                "ArrayTensorProduct",
                "ArrayDiagonal",
                "ArrayContraction",
                "_permute_dims",
            ]

            assert trace[1][1][1:] == tuple(
                (axis, rank + 2 + axis)
                for axis in range(rank)
            )
            assert trace[2][1][1:] == ((1, 2),)
            assert tuple(trace[3][1][1]) == (
                tuple(range(2, rank + 2)) + (0, 1)
            )
        else:
            a = rank if left_participates else 0
            b = rank if right_participates else 0
            assert trace[1][1][1:] == (
                (a + 1, a + b + 2),
            )

            if rank and right_participates:
                assert operations == [
                    "ArrayTensorProduct",
                    "ArrayContraction",
                    "_permute_dims",
                ]
                assert tuple(trace[2][1][1]) == (
                    tuple(range(1, rank + 1))
                    + (0, rank + 1)
                )
            else:
                assert operations == [
                    "ArrayTensorProduct",
                    "ArrayContraction",
                ]
