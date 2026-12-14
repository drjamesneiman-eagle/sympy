from itertools import product

from sympy.concrete.summations import Sum
from sympy.core.add import Add
from sympy.core.mul import Mul
from sympy.core.numbers import Integer
from sympy.core.symbol import Dummy
from sympy.core.sympify import sympify
from sympy.matrices.expressions.matexpr import MatrixElement, MatrixExpr
from sympy.matrices.expressions.matmul import MatMul
from sympy.matrices.expressions.special import MatrixUnit

from .array_expressions import (
    ArrayAdd,
    ArrayContraction,
    ArrayDiagonal,
    ArrayElement,
    ArrayElementwiseApplyFunc,
    ArrayTensorProduct,
    PermuteDims,
    Reshape,
    ZeroArray,
    _ArrayExpr,
    _is_plain_scalar,
)
from .utils import _find_binding_conflict, _find_derivative_conflict


def _validate_contraction_indices(expr):
    """
    Validate the contraction axes of an ArrayContraction expression.

    Checks that every contraction axis is within the operand's rank
    and that no axis occurs more than once.

    Parameters
    ==========

    expr : ArrayContraction
        The contraction expression to validate.

    Raises
    ======

    ValueError
        An axis is out of range or occurs more than once.
    """
    rank = len(expr.expr.shape)
    seen = set()

    for group in expr.contraction_indices:
        for axis in group:
            if axis < 0 or axis >= rank:
                raise ValueError(
                    f"Contraction axis {axis} is outside valid range "
                    f"[0, {rank - 1}]"
                )

            if axis in seen:
                raise ValueError(
                    f"Contraction axis {axis} is specified more than once"
                )

            seen.add(axis)


def _reshape_indices(indices, source_shape, target_shape):
    """
    Map target array indices to the corresponding source array indices.

    Computes the row-major linear offset represented by ``indices``
    in ``target_shape``, then converts that offset into coordinates
    in ``source_shape``. Supports both concrete and symbolic
    dimensions and indices.

    The source and target shapes are assumed to describe the same
    number of components. Shape compatibility and index validity
    are the responsibility of the caller.

    Parameters
    ==========

    indices : tuple
        The indices into the target shape.

    source_shape : tuple
        The dimensions of the original array.

    target_shape : tuple
        The dimensions of the reshaped array.

    Returns
    =======

    tuple
        The corresponding indices into the source array.
    """
    if len(indices) != len(target_shape):
        raise ValueError("Incorrect number of target indices")

    # Convert target coordinates to a row-major linear index.
    linear_index = 0
    for index, dimension in zip(indices, target_shape):
        linear_index = linear_index * dimension + index

    # Convert the linear index to source coordinates.
    source_indices = []
    for dimension in reversed(source_shape):
        linear_index, remainder = divmod(linear_index, dimension)
        source_indices.append(remainder)

    return tuple(reversed(source_indices))


def _select_contraction_component(expr, indices, selector):
    """
    Select a component of an ArrayContraction expression.

    Assigns the supplied indices to the free axes of the operand,
    then sums over the contracted axes. Concrete dimensions are
    explicitly enumerated; symbolic dimensions produce symbolic
    summations.

    Parameters
    ==========

    expr : ArrayContraction
        The contraction expression.

    indices : tuple
        The indices specifying the requested output component.

    selector : callable
        Component-selection function accepting an expression and
        a tuple of indices. The callback preserves the selection
        policy of the enclosing recursive operation.

    Returns
    =======

    Expr
        The selected component, including any required summations.

    Notes
    =====

    Each contraction group uses a common index for all its axes.
    Symbolic summation indices are represented by fresh Dummy objects
    to avoid collisions with existing symbols.
    """

    operand = expr.expr
    groups = expr.contraction_indices
    free_axes = [
        axis for axis in range(len(operand.shape))
        if not any(axis in group for group in groups)
    ]

    if len(indices) != len(free_axes):
        raise IndexError("Incorrect number of component indices")

    base_indices = [None] * len(operand.shape)

    for axis, index in zip(free_axes, indices):
        base_indices[axis] = index

    concrete_groups = []
    symbolic_groups = []

    for group in groups:
        dimensions = [operand.shape[axis] for axis in group]
        if any(dimension == -1 for dimension in dimensions):
            raise ValueError(
                "Cannot select a component of a contraction with unknown dimensions"
            )
        dimension = sympify(dimensions[0])

        if dimension.is_Integer:
            concrete_groups.append((group, range(int(dimension))))
        else:
            symbolic_groups.append((group, dimension))

    terms = []

    concrete_ranges = [values for _, values in concrete_groups]

    for concrete_values in product(*concrete_ranges):
        current_indices = base_indices.copy()

        for (group, _), value in zip(concrete_groups, concrete_values):
            for axis in group:
                current_indices[axis] = Integer(value)

        limits = []

        for group, dimension in symbolic_groups:
            summation_index = Dummy('k', integer=True)

            for axis in group:
                current_indices[axis] = summation_index

            limits.append((summation_index, 0, dimension - 1))

        summand = selector(operand, tuple(current_indices))

        if limits:
            terms.append(Sum(summand, *limits))
        else:
            terms.append(summand)

    return Add(*terms)


def _select_axes(expr, selections):
    """
    Select the specified axes while retaining the remaining axes.

    A selection known to be integer-valued fixes an axis at the
    specified coordinate. A ``None`` selection retains the axis.

    Parameters
    ==========

    expr : ArrayExpr
        The array expression from which to select the axes.

    selections : tuple
        One entry per axis. An integer-valued expression selects
        a coordinate; ``None`` retains the corresponding axis.
        Selections known to be negative are rejected.

    Returns
    =======

    ArrayExpr or Expr
        The selected expression, with retained axes in their
        original relative order.

    Raises
    ======

    IndexError
        The number of selections does not match the array rank.

    ValueError
        A selection is not known to be integer-valued, is known
        to be negative, or is outside a concrete axis dimension.

    Notes
    =====

    Selected axes are paired whenever possible. Each pair is
    contracted with the two axes of a matrix unit. If the number
    of selected axes is odd, the remaining axis is contracted
    with the first axis of a column matrix unit.

    Retained axes remain free and require no identity
    contractions. The singleton axis introduced by an unpaired
    selection is removed by reshaping the result to the retained
    dimensions.

    Explicit upper-bound validation occurs when both the dimension
    and coordinate are concrete integers.
    """

    shape = expr.shape

    if len(selections) != len(shape):
        raise IndexError(
            "Number of selections does not match the array rank"
        )

    rank = len(shape)
    selected_axes = []

    for axis, (dimension, selection) in enumerate(
        zip(shape, selections)
    ):
        if selection is None:
            continue

        dimension = sympify(dimension)
        selection = sympify(selection)

        if selection.is_integer is not True:
            raise ValueError("Array indices must be integers")

        if selection.is_negative is True:
            raise ValueError("Array indices must be non-negative")

        if dimension.is_Integer and selection.is_Integer:
            if selection >= dimension:
                raise ValueError("shape is out of bounds")

        selected_axes.append((axis, dimension, selection))

    if isinstance(expr, ZeroArray):
        return ZeroArray(*(
            dimension
            for dimension, selection in zip(shape, selections)
            if selection is None
        ))

    if not selected_axes:
        return expr

    selectors = []
    contractions = []

    for position in range(0, len(selected_axes) - 1, 2):
        axis1, dimension1, index1 = selected_axes[position]
        axis2, dimension2, index2 = selected_axes[position + 1]

        selector_axis = rank + 2*len(selectors)

        selectors.append(
            MatrixUnit(dimension1, dimension2, index1, index2)
        )

        contractions.extend([
            (axis1, selector_axis),
            (axis2, selector_axis + 1),
        ])

    if len(selected_axes) % 2:
        axis, dimension, index = selected_axes[-1]

        selector_axis = rank + 2*len(selectors)

        selectors.append(
            MatrixUnit(dimension, 1, index, 0)
        )

        contractions.append((axis, selector_axis))

    tensor_product = ArrayTensorProduct(expr, *selectors)
    result = ArrayContraction(tensor_product, *contractions)

    result_shape = tuple(
        dimension
        for dimension, selection in zip(shape, selections)
        if selection is None
    )

    if result.shape != result_shape:
        result = Reshape(result, result_shape)

    return result


def _select_component(expr, indices, *, preserve_matrix=None):
    """
    Select a component of an array expression.

    Recursively evaluates the component specified by ``indices``,
    translating the indices as necessary for the structure of
    ``expr``. Supports array operations including tensor products,
    contractions, diagonals, permutations, and reshapes. Delegates
    other indexable expressions to their existing indexing
    implementations.

    Parameters
    ==========

    expr : ArrayExpr or MatrixExpr
        The symbolic array or matrix expression from which to select a component.

    indices : tuple
        The indices specifying the component to select.

    preserve_matrix : callable, optional
        Predicate accepting a matrix expression. If it returns ``True``,
        component selection returns a ``MatrixElement`` without expanding
        the matrix expression. The predicate is shared throughout recursive
        component selection. If ``None``, the ordinary component selection
        behavior is used.

    Returns
    =======

    Expr
        The selected scalar expression, which may contain symbolic
        sums when the array expression includes symbolic contractions.

    Notes
    =====

    This is an internal helper intended for use by other array
    expression operations. It is not a public API.

    Immediate elementwise function application rejects detected
    lexical binding conflicts and substitution-dependent unevaluated
    derivatives. These checks do not establish the general safety
    of symbolic substitution.

    Index validation precedes the matrix preservation decision.
    This allows callers to defer component expansion without
    bypassing index validation.
    """

    def _map_permuted_indices(indices, permutation):
        inverse = permutation**-1
        return tuple(indices[inverse(i)] for i in range(len(indices)))

    def select(expr, indices):
        indices = tuple(indices)
        ArrayElement._check_shape(expr, indices)

        if (
            preserve_matrix is not None
            and isinstance(expr, MatrixExpr)
            and preserve_matrix(expr)
        ):
            return MatrixElement(expr, *indices)

        if isinstance(expr, PermuteDims):
            permutation = expr.args[1]
            original_indices = _map_permuted_indices(
                indices, permutation
            )
            return select(expr.args[0], original_indices)

        if isinstance(expr, ArrayAdd):
            return Add(*(
                select(arg, indices)
                for arg in expr.args
            ))

        if isinstance(expr, ArrayTensorProduct):
            selected_factors = []
            offset = 0

            for arg in expr.args:
                if _is_plain_scalar(arg):
                    # Ordinary scalar coefficient: consumes no indices.
                    selected_factors.append(arg)
                    continue

                # Structured rank-zero factors consume no indices
                # but still require recursive component selection.
                rank = len(arg.shape)
                arg_indices = indices[offset:offset + rank]

                selected_factors.append(
                    select(arg, arg_indices)
                )

                offset += rank

            if offset != len(indices):
                raise ValueError(
                    f"Consumed {offset} indices but received {len(indices)}"
                )

            return Mul(*selected_factors)

        if isinstance(expr, ArrayContraction):
            _validate_contraction_indices(expr)
            return _select_contraction_component(
                expr,
                indices,
                select
            )

        if isinstance(expr, ArrayDiagonal):
            operand = expr.expr
            groups = expr.diagonal_indices
            free_axes = [
                axis for axis in range(len(operand.shape))
                if not any(axis in group for group in groups)
            ]

            if len(indices) != len(free_axes) + len(groups):
                raise IndexError("Incorrect number of component indices")

            original_indices = [None] * len(operand.shape)

            for axis, index in zip(free_axes, indices):
                original_indices[axis] = index

            # ArrayDiagonal places the retained free axes first,
            # followed by one axis for each diagonal group.
            diagonal_indices = indices[len(free_axes):]

            for group, index in zip(groups, diagonal_indices):
                for axis in group:
                    original_indices[axis] = index

            return select(operand, tuple(original_indices))

        if isinstance(expr, MatMul):
            return expr[indices]

        if isinstance(expr, Mul):
            array_args = [
                arg for arg in expr.args
                if isinstance(arg, _ArrayExpr)
            ]

            if len(array_args) != 1:
                raise ValueError(
                    f"Expected exactly one array expression operand, "
                    f"found {len(array_args)}"
                )

            array_arg = array_args[0]

            scalar_args = [
                arg for arg in expr.args
                if not isinstance(arg, _ArrayExpr)
            ]

            selected_array = select(array_arg, indices)
            return Mul(*scalar_args, selected_array)

        if isinstance(expr, ArrayElementwiseApplyFunc):
            operand_component = select(expr.expr, indices)
            function = expr.function

            if _find_derivative_conflict(
                function.expr, function.variables
            ) is not None:
                raise NotImplementedError(
                    "Elementwise component selection with "
                    "substitution-dependent unevaluated "
                    "derivatives is not supported."
                )

            conflict_symbols = (
                set(function.variables)
                | operand_component.free_symbols
            )

            if _find_binding_conflict(
                function.expr, conflict_symbols
            ) is not None:
                raise NotImplementedError(
                    "Elementwise component selection with conflicting "
                    "bound variables is not supported."
                )

            return function(operand_component)

        if isinstance(expr, Reshape):
            if any(dim.is_zero is True for dim in expr.shape):
                raise ValueError("Index not valid with an empty array")

            source_indices = _reshape_indices(
                indices, expr.expr.shape, expr.shape
            )

            return select(expr.expr, source_indices)

        # Base case: an expression whose component can be selected directly.
        return expr[indices]

    return select(expr, indices)
