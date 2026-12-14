from sympy import (
    floor, Lambda, Array, Dummy, MatrixSymbol, Mod, Sum, Trace, symbols
)
from sympy.core.function import Derivative, Function
from sympy.core.singleton import S
from sympy.matrices.expressions.special import MatrixUnit
from sympy.matrices.immutable import ImmutableDenseMatrix
from sympy.tensor.array.expressions.array_expressions import (
    ArrayAdd,
    ArrayContraction,
    ArrayDiagonal,
    ArrayElement,
    ArrayElementwiseApplyFunc,
    ArraySymbol,
    ArrayTensorProduct,
    PermuteDims,
    Reshape,
    ZeroArray,
)
from sympy.tensor.array.expressions.array_component import _select_component, _select_axes
from sympy.testing.pytest import raises
import pytest


def test_select_component_tensor_product():
    A = ArraySymbol('A', (2, 3))
    B = ArraySymbol('B', (3, 2))
    expr = ArrayTensorProduct(A, B)
    assert _select_component(expr, (1, 2, 0, 1)) == A[1, 2]*B[0, 1]


def test_select_component_array_add():
    A = ArraySymbol('A', (2, 3))
    B = ArraySymbol('B', (2, 3))
    expr = ArrayAdd(A, B)
    assert _select_component(expr, (1, 2)) == A[1, 2] + B[1, 2]


def test_select_component_permute_dims():
    A = ArraySymbol('A', (2, 3))
    expr = PermuteDims(A, [1, 0])
    assert _select_component(expr, (2, 1)) == A[1, 2]


def test_select_component_permute_dims_rank3():
    A = ArraySymbol('A', (2, 3, 4))
    expr = PermuteDims(A, [2, 0, 1])
    assert _select_component(expr, (3, 1, 2)) == A[1, 2, 3]


def test_select_component_array_contraction():
    A = ArraySymbol('A', (3, 3))
    expr = ArrayContraction(A, (0, 1))
    assert _select_component(expr, ()) == A[0, 0] + A[1, 1] + A[2, 2]


def test_select_component_contraction_explicit_matrix():
    A = ImmutableDenseMatrix([[2, 3], [5, 7]])
    expr = ArrayContraction(A, (0, 1))
    assert _select_component(expr, ()) == 9


def test_select_component_out_of_bounds_through_reshape():
    A = ArraySymbol('A', (2, 3))
    expr = Reshape(A, (3, 2))
    with pytest.raises(ValueError, match="shape is out of bounds"):
        _select_component(expr, (0, 2))


def test_select_component_out_of_bounds_through_empty_contraction():
    A = ArraySymbol('A', (2, 0))
    expr = ArrayContraction(A, (1,))
    with pytest.raises(ValueError, match="shape is out of bounds"):
        _select_component(expr, (2,))


def test_select_axes_rank0_array():
    A = ArraySymbol('A', ())
    assert _select_axes(A, ()) is A


def test_select_axes_zero_array_all_axes_selected():
    A = ZeroArray(2, 3, 4)
    assert _select_axes(A, (1, 2, 3)) is S.Zero


def test_select_axes_retains_zero_dimension():
    A = ArraySymbol('A', (2, 0, 3))
    result = _select_axes(A, (None, None, 1))
    assert result.shape == (2, 0)


def test_select_axes_rejects_selection_from_zero_dimension():
    A = ArraySymbol('A', (2, 0, 3))
    with pytest.raises(
        ValueError, match="shape is out of bounds"
    ):
        _select_axes(A, (None, 0, None))


def test_select_axes_invalid_selection_count():
    for A in (ArraySymbol('A', (2, 3, 4)), ZeroArray(2, 3, 4)):
        for selections in (
            (None, None),
            (None, None, None, None),
        ):
            with pytest.raises(
                IndexError,
                match="Number of selections does not match the array rank",
            ):
                _select_axes(A, selections)


def test_select_component_contraction_with_unknown_dimension():
    A = ArraySymbol('A', (-1, 3))
    B = ArraySymbol('B', (3, -1))
    for array in (A, B):
        expr = ArrayContraction(array, (0, 1))
        with pytest.raises(
            ValueError,
            match="Cannot select a component of a contraction with unknown dimensions",
        ):
            _select_component(expr, ())


def test_select_component_array_contraction_with_free_axis():
    A = ArraySymbol('A', (2, 3, 3))
    expr = ArrayContraction(A, (1, 2))
    assert _select_component(expr, (1,)) == (
        A[1, 0, 0] + A[1, 1, 1] + A[1, 2, 2]
    )


def test_select_axes_retaining_leading_axes():
    A = ArraySymbol('A', (2, 3, 2, 2))
    result = _select_axes(
        A, (None, None, 0, 1)
    )
    assert result.shape == (2, 3)
    assert result.as_explicit() == Array([
        [A[0, 0, 0, 1], A[0, 1, 0, 1], A[0, 2, 0, 1]],
        [A[1, 0, 0, 1], A[1, 1, 0, 1], A[1, 2, 0, 1]],
    ])


def test_select_axes_all_axes_selected():
    A = ArraySymbol('A', (2, 3, 4))
    result = _select_axes(A, (1, 2, 3))
    assert result.shape == ()
    assert result == Reshape(
        ArrayContraction(
            ArrayTensorProduct(
                A,
                MatrixUnit(2, 3, 1, 2),
                MatrixUnit(4, 1, 3, 0),
            ),
            (0, 3), (1, 4), (2, 5),
        ),
        (),
    )


def test_select_axes_all_axes_selected_even_rank():
    A = ArraySymbol('A', (2, 3, 4, 5))
    result = _select_axes(A, (1, 0, 2, 3))
    expected = ArrayContraction(
        ArrayTensorProduct(
            A,
            MatrixUnit(2, 3, 1, 0),
            MatrixUnit(4, 5, 2, 3),
        ),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    assert result == expected
    assert result.shape == ()
    assert result.as_explicit() == A.as_explicit()[1, 0, 2, 3]


def test_select_axes_retains_all_axes():
    A = ArraySymbol('A', (2, 3, 4))
    result = _select_axes(A, (None, None, None))
    assert result is A


def test_select_axes_rejects_noninteger_index():
    A = ArraySymbol('A', (2, 3, 4))
    with pytest.raises(
        ValueError, match="Array indices must be integers"
    ):
        _select_axes(A, (None, 1.5, None))


def test_select_axes_symbolic_index():
    A = ArraySymbol('A', (2, 3, 4))
    i = symbols('i', integer=True)
    result = _select_axes(A, (None, i, None))
    assert result.shape == (2, 4)
    assert result.has(i)


def test_select_axes_symbolic_index_with_concrete_dimension():
    A = ArraySymbol('A', (2, 3, 4))
    i = symbols('i', integer=True, nonnegative=True)
    result = _select_axes(A, (None, i, None))
    assert result.shape == (2, 4)
    for index in range(3):
        assert result.subs(i, index).as_explicit() == (
            A.as_explicit()[:, index, :]
        )


def test_select_axes_symbolic_dimension():
    m, n = symbols('m n', integer=True, positive=True)
    A = ArraySymbol('A', (m, n, 3))
    result = _select_axes(A, (None, 1, None))
    assert result.shape == (m, 3)


def test_select_axes_nonadjacent_axes():
    A = ArraySymbol('A', (2, 3, 4, 5))
    result = _select_axes(A, (1, None, 2, None))
    expected = ArrayContraction(
        ArrayTensorProduct(
            A,
            MatrixUnit(2, 4, 1, 2),
        ),
        (0, 4), (2, 5),
    )
    assert result == expected
    assert result.shape == (3, 5)
    assert result.as_explicit() == A.as_explicit()[1, :, 2, :]


def test_select_axes_retains_singleton_dimensions():
    A = ArraySymbol('A', (1, 3, 1, 2))
    result = _select_axes(A, (None, 1, None, None))
    assert result.shape == (1, 1, 2)
    assert result.as_explicit() == A.as_explicit()[:, 1, :, :]


def test_select_axes_rejects_negative_index():
    A = ArraySymbol('A', (2, 3, 4))
    with pytest.raises(
        ValueError, match="Array indices must be non-negative"
    ):
        _select_axes(A, (None, -1, None))


def test_select_axes_explicit_matrix():
    A = ImmutableDenseMatrix([[2, 3], [5, 7]])
    result = _select_axes(A, (1, None))
    assert result.shape == (2,)
    assert _select_component(result, (0,)) == 5
    assert _select_component(result, (1,)) == 7


def test_select_axes_explicit_matrix_out_of_bounds():
    A = ImmutableDenseMatrix([[2, 3], [5, 7]])
    with pytest.raises(ValueError, match="shape is out of bounds"):
        _select_axes(A, (2, None))


def test_select_axes_rejects_out_of_bounds_index():
    A = ArraySymbol('A', (2, 3, 4))
    with pytest.raises(
        ValueError, match="shape is out of bounds"
    ):
        _select_axes(A, (None, 3, None))


def test_select_axes_zero_array():
    expr = ZeroArray(2, 3, 3, 4)
    result = _select_axes(
        expr,
        (None, None, 1, 2),
    )
    assert isinstance(result, ZeroArray)
    assert result.shape == (2, 3)
    assert result == ZeroArray(2, 3)


def test_select_axes_zero_array_rejects_invalid_index():
    expr = ZeroArray(2, 3, 4)
    with pytest.raises(ValueError, match="shape is out of bounds"):
        _select_axes(expr, (None, 3, None))


def test_select_axes_permuted_array():
    A = ArraySymbol('A', (2, 2, 2, 2))
    permuted = PermuteDims(
        A,
        index_order_old="abcd",
        index_order_new="bcad",
    )
    result = _select_axes(
        permuted, (None, None, None, 1)
    )
    expected = permuted.as_explicit()[:, :, :, 1]
    assert result.shape == (2, 2, 2)
    assert result.as_explicit() == expected


def test_select_axes_rectangular_array():
    A = ArraySymbol('A', (2, 3, 4))
    result = _select_axes(A, (None, 1, None))
    expected = A.as_explicit()[:, 1, :]
    assert result.shape == (2, 4)
    assert result.as_explicit() == expected


def test_select_component_array_diagonal():
    A = ArraySymbol('A', (3, 3))
    expr = ArrayDiagonal(A, (0, 1))
    assert _select_component(expr, (2,)) == A[2, 2]


def test_select_component_reshape():
    A = ArraySymbol('A', (2, 3))
    expr = Reshape(A, (3, 2))
    assert _select_component(expr, (1, 1)) == A[1, 0]


def test_select_component_symbolic_reshape():
    n, m = symbols('n m', integer=True, positive=True)
    i, j = symbols('i j', integer=True)
    A = ArraySymbol('A', (n, m))
    expr = Reshape(A, (m, n))
    result = _select_component(expr, (i, j))
    linear_index = i*n + j
    expected = A[
        Mod(floor(linear_index/m), n),
        Mod(linear_index, m)
    ]
    assert result == expected


def test_select_component_elementwise_apply_func():
    A = ArraySymbol('A', (2, 3))
    x = symbols('x')
    expr = ArrayElementwiseApplyFunc(Lambda(x, x**2), A)
    assert _select_component(expr, (1, 2)) == A[1, 2]**2


def test_select_component_elementwise_nonconflicting_bound_variables():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    U = Array([[0, 1, 2], [3, 4, 5]])
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, d**2 + 1), U
    )
    assert _select_component(expr, (0, 2)) == 5
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, Sum(d + k, (k, 0, 1))), U
    )
    result = _select_component(expr, (0, 2))
    assert result == Sum(2 + k, (k, 0, 1))
    assert result.doit() == 5
    assert result.free_symbols == set()


def test_select_component_elementwise_conflicting_formal_parameter():
    d = Dummy("d", integer=True, nonnegative=True)
    U = Array([[0, 1, 2], [3, 4, 5]])
    bodies = [
        d + Sum(d, (d, 0, 1)),
        Sum(d, (d, 0, 1)),
    ]
    assert d in bodies[0].free_symbols
    assert d not in bodies[1].free_symbols
    for body in bodies:
        expr = ArrayElementwiseApplyFunc(
            Lambda(d, body), U
        )
        with pytest.raises(
            NotImplementedError,
            match="conflicting bound variables"
        ):
            _select_component(expr, (0, 2))


def test_select_component_elementwise_component_binding_precision():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    U = Array([[0, 1, k], [3, 4, 5]])
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, Sum(d + k, (k, 0, 1))), U
    )
    assert k in U.free_symbols
    for i in range(2):
        for j in range(3):
            indices = (i, j)
            if indices == (0, 2):
                with pytest.raises(
                    NotImplementedError,
                    match="conflicting bound variables"
                ):
                    _select_component(expr, indices)
            else:
                result = _select_component(expr, indices)
                expected = 2*U[indices] + 1
                assert result.doit() == expected
                assert result.free_symbols == set()


def test_select_component_elementwise_distinct_bound_variables():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    k_distinct = Dummy("k", integer=True, nonnegative=True)
    assert k != k_distinct
    U = Array([[0, 1, k], [3, 4, 5]])
    expr = ArrayElementwiseApplyFunc(
        Lambda(
            d,
            Sum(d + k_distinct, (k_distinct, 0, 1))
        ),
        U
    )
    result = _select_component(expr, (0, 2))
    assert result == Sum(
        k + k_distinct, (k_distinct, 0, 1)
    )
    assert result.doit().simplify() == 2*k + 1
    assert result.free_symbols == {k}


def test_select_component_elementwise_binding_independence():
    d = Dummy("d", integer=True, nonnegative=True)
    k = Dummy("k", integer=True, nonnegative=True)
    U = Array([[0, 1, k], [3, 4, 5]])
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, d), U
    )
    result = _select_component(expr, (0, 2))
    assert result == k
    assert result.free_symbols == {k}
    body = Sum(k, (k, 0, 1))
    assert d not in body.free_symbols
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, body), U
    )
    result = _select_component(expr, (0, 1))
    assert result == body
    assert result.doit() == 1
    assert result.free_symbols == set()


def test_select_component_elementwise_derivative_safety():
    d = Dummy("d")
    t = Dummy("t")
    f = Function("f")
    U = Array([2, 3])
    independent = Derivative(f(t), t, evaluate=False)
    dependent = Derivative(f(d), d, evaluate=False)
    mixed = Derivative(f(d, t), t, evaluate=False)
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, d + independent), U
    )
    assert _select_component(expr, (0,)) == 2 + independent
    assert _select_component(expr, (1,)) == 3 + independent
    for body in (dependent, mixed):
        expr = ArrayElementwiseApplyFunc(
            Lambda(d, body), U
        )
        with pytest.raises(
            NotImplementedError,
            match="substitution-dependent unevaluated derivatives",
        ):
            _select_component(expr, (0,))


def test_select_component_elementwise_safety_ordering():
    d = Dummy("d")
    k = Dummy("k", integer=True)
    f = Function("f")
    U = Array([k, 2])
    body = (
        Derivative(f(d), d, evaluate=False)
        + Sum(d + k, (k, 0, 1))
    )
    expr = ArrayElementwiseApplyFunc(
        Lambda(d, body), U
    )

    # Both derivative and lexical-binding conflicts exist.
    # Derivative validation must take precedence.
    with pytest.raises(
        NotImplementedError,
        match="substitution-dependent unevaluated derivatives",
    ):
        _select_component(expr, (0,))

    # Index-count validation must precede function application.
    with pytest.raises(IndexError):
        _select_component(expr, (0, 0))

    # Index-bound validation must also precede function application.
    with pytest.raises(
        ValueError,
        match="shape is out of bounds",
    ):
        _select_component(expr, (2,))


def test_select_component_scalar_mul():
    A = ArraySymbol('A', (2, 3))
    expr = 3*A
    assert _select_component(expr, (1, 2)) == 3*A[1, 2]


def test_select_component_matmul():
    A = MatrixSymbol('A', 2, 3)
    B = MatrixSymbol('B', 3, 4)
    expr = A*B
    assert _select_component(expr, (1, 2)) == (
        A[1, 0]*B[0, 2]
        + A[1, 1]*B[1, 2]
        + A[1, 2]*B[2, 2]
    )


def test_select_component_matmul_with_array_element_indices():
    M = MatrixSymbol('M', 2, 2)
    N = MatrixSymbol('N', 2, 2)
    element = ArrayElement(M*N, (0, 0))

    assert _select_component(
        element.name, element.indices
    ) == M[0, 0]*N[0, 0] + M[0, 1]*N[1, 0]


def test_select_component_symbolic_contraction():
    n = symbols('n', integer=True, positive=True)
    A = ArraySymbol('A', (n, n))
    expr = ArrayContraction(A, (0, 1))
    result = _select_component(expr, ())
    assert isinstance(result, Sum)
    assert result.limits[0][1:] == (0, n - 1)
    assert result.function == A[result.limits[0][0], result.limits[0][0]]


def test_select_component_contraction_of_tensor_product():
    A = ArraySymbol('A', (2, 3))
    B = ArraySymbol('B', (3, 2))
    expr = ArrayContraction(ArrayTensorProduct(A, B), (1, 2))
    assert _select_component(expr, (1, 1)) == (
        A[1, 0]*B[0, 1]
        + A[1, 1]*B[1, 1]
        + A[1, 2]*B[2, 1]
    )


def test_select_component_multiple_contraction_groups():
    A = ArraySymbol('A', (2, 2, 2, 2))
    expr = ArrayContraction(A, (0, 1), (2, 3))
    expected = (
        A[0, 0, 0, 0]
        + A[0, 0, 1, 1]
        + A[1, 1, 0, 0]
        + A[1, 1, 1, 1]
    )
    assert _select_component(expr, ()) == expected


def test_select_component_mixed_contraction_groups():
    n = symbols('n', integer=True, positive=True)
    A = ArraySymbol('A', (2, 2, n, n))
    expr = ArrayContraction(A, (0, 1), (2, 3))
    result = _select_component(expr, ())
    assert len(result.args) == 2
    for i in (0, 1):
        matching_terms = [
            term for term in result.args
            if isinstance(term, Sum)
            and term.function == A[i, i, term.limits[0][0],
                                    term.limits[0][0]]
        ]
        assert len(matching_terms) == 1
        assert matching_terms[0].limits[0][1:] == (0, n - 1)


def test_select_component_multiple_symbolic_contraction_groups():
    n, m = symbols('n m', integer=True, positive=True)
    A = ArraySymbol('A', (n, n, m, m))
    expr = ArrayContraction(A, (0, 1), (2, 3))
    result = _select_component(expr, ())
    assert isinstance(result, Sum)
    assert len(result.limits) == 2
    assert result.limits[0][1:] == (0, n - 1)
    assert result.limits[1][1:] == (0, m - 1)
    k, j = result.limits[0][0], result.limits[1][0]
    assert result.function == A[k, k, j, j]


def test_select_component_nested_contractions():
    A = ArraySymbol('A', (2, 2, 2, 2))
    inner = ArrayContraction(A, (0, 1))
    expr = ArrayContraction(inner, (0, 1))
    assert _select_component(expr, ()) == (
        A[0, 0, 0, 0]
        + A[0, 0, 1, 1]
        + A[1, 1, 0, 0]
        + A[1, 1, 1, 1]
    )


def test_select_component_multiple_diagonal_groups():
    A = ArraySymbol('A', (2, 2, 3, 3))
    expr = ArrayDiagonal(A, (0, 1), (2, 3))
    assert _select_component(expr, (1, 2)) == A[1, 1, 2, 2]


def test_select_component_diagonal_then_contraction():
    A = ArraySymbol('A', (2, 2, 3, 3))
    diagonal = ArrayDiagonal(A, (0, 1))
    expr = ArrayContraction(diagonal, (0, 1))
    assert _select_component(expr, (1,)) == (
        A[1, 1, 0, 0]
        + A[1, 1, 1, 1]
        + A[1, 1, 2, 2]
    )


def test_select_component_permute_dims_around_diagonal():
    A = ArraySymbol('A', (2, 2, 3, 3))
    diagonal = ArrayDiagonal(A, (0, 1))
    expr = PermuteDims(diagonal, [2, 0, 1])
    assert _select_component(expr, (1, 2, 0)) == A[1, 1, 2, 0]


def test_select_component_reshape_in_tensor_product():
    A = ArraySymbol('A', (2, 3))
    B = ArraySymbol('B', (2,))
    reshaped = Reshape(A, (3, 2))
    expr = ArrayTensorProduct(reshaped, B)
    assert _select_component(expr, (1, 1, 0)) == A[1, 0]*B[0]


def test_select_component_permute_dims_around_reshape():
    A = ArraySymbol('A', (2, 3))
    reshaped = Reshape(A, (3, 2))
    expr = PermuteDims(reshaped, [1, 0])
    assert _select_component(expr, (1, 2)) == A[1, 2]


def test_select_component_invalid_index_count():
    A = ArraySymbol('A', (2, 3))
    B = ArraySymbol('B', (2, 3))
    C = ArraySymbol('C', (2, 2))
    expressions = [
        A,
        ArrayAdd(A, B),
        ArrayTensorProduct(A, B),
        PermuteDims(A, [1, 0]),
        Reshape(A, (3, 2)),
        ArrayDiagonal(C, (0, 1)),
    ]

    for expr in expressions:
        rank = len(expr.shape)
        with raises(IndexError):
            _select_component(expr, (0,) * (rank - 1))
        with raises(IndexError):
            _select_component(expr, (0,) * (rank + 1))

    scalar_contraction = ArrayContraction(C, (0, 1))

    # An empty index tuple is valid for a scalar.
    assert _select_component(scalar_contraction, ()) == (
        C[0, 0] + C[1, 1]
    )

    # A scalar cannot be selected with an index.
    with raises(IndexError):
        _select_component(scalar_contraction, (0,))


def test_select_component_invalid_index_count_through_scalar_mul():
    A = ArraySymbol('A', (2, 3))
    B = ArraySymbol('B', (2, 3))
    expr = 3 * ArrayAdd(A, B)
    with raises(IndexError):
        _select_component(expr, (0,))
    with raises(IndexError):
        _select_component(expr, (0, 1, 2))


def test_select_component_invalid_index_count_through_scalar_mul_tensor_product():
    A = ArraySymbol('A', (2, 3))
    B = ArraySymbol('B', (3, 2))
    expr = 3 * ArrayTensorProduct(A, B)
    with raises(IndexError):
        _select_component(expr, (0, 1, 2))
    with raises(IndexError):
        _select_component(expr, (0, 1, 2, 3, 0))


def test_select_component_out_of_bounds_index():
    A = ArraySymbol('A', (2, 3))
    with raises(ValueError):
        _select_component(A, (2, 0))
    with raises(ValueError):
        _select_component(A, (0, 3))


def test_select_component_out_of_bounds_through_permute_dims():
    A = ArraySymbol('A', (2, 3))
    expr = PermuteDims(A, [1, 0])
    with raises(ValueError):
        _select_component(expr, (0, 2))


def test_select_component_tensor_product_with_scalar():
    M = MatrixSymbol('M', 2, 2)
    expr = ArrayTensorProduct(Trace(M), M)
    assert _select_component(expr, (0, 1)) == Trace(M)*M[0, 1]


def test_select_component_tensor_product_with_rank0_array():
    M = MatrixSymbol('M', 2, 2)
    N = MatrixSymbol('N', 2, 2)
    scalar = ArrayContraction(
        ArrayTensorProduct(M, N), (0, 2), (1, 3)
    )
    expr = ArrayTensorProduct(scalar, M)
    expected = (
        M[0, 0]*N[0, 0]
        + M[0, 1]*N[0, 1]
        + M[1, 0]*N[1, 0]
        + M[1, 1]*N[1, 1]
    )*M[0, 1]
    assert _select_component(expr, (0, 1)) == expected
