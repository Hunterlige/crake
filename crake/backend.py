"""What a model provides to the engine. The engine owns threads, memory and batching."""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import pyarrow as pa

from crake.api import ContextSpec, ModelInfo, Result

Checkpoint = Callable[[], None]
"""Called by a fit as often as it can: every few tens of milliseconds for contexts of a few
thousand rows. A single large tensor operation or a library's preprocessing takes longer.

The engine may raise from it to abandon the fit, or change torch's number of threads, which
is the number a model should use.
"""


class Fitted(Protocol):
    """A fitted context: immutable, and independent of every other one."""

    @property
    def nbytes(self) -> int:
        """The memory it holds, without the weights, which all contexts share."""
        ...


class Backend[F: Fitted](Protocol):
    """One loaded model. The engine calls every model's `fit` from one thread and every
    `predict` from another. So a predict may overlap a fit, also of the same model, but
    never another predict, nor a fit another fit.

    What a fit keeps in the model while it runs must therefore not reach a predict.
    Randomness comes only from the spec's seed, never from global generators.
    """

    @property
    def info(self) -> ModelInfo: ...

    def fit(self, spec: ContextSpec, checkpoint: Checkpoint) -> F:
        """Do all the work that does not depend on the query rows.

        The engine has checked the task, rows and features against `info`.

        Raises InvalidRequestError or TooLargeError.
        """
        ...

    def predict(self, fitted: F, rows: pa.Table) -> Result:
        """Answer `rows`, each independently of the others. `timing` is left unset.

        Raises InvalidRequestError.
        """
        ...


@runtime_checkable
class SharesFewRows(Protocol):
    """A backend that knows how many threads help it with few rows on this CPU. Others may leave
    this out, and a single row then gets 2."""

    def few_rows_threads(self) -> int:
        """The engine gives a predict at least so many, if it has them, and a quarter of
        them beside a fit. The model may use fewer, where a small context does not keep them
        busy."""
        ...


@runtime_checkable
class Foresees(Protocol):
    """A backend that knows something of a context's size before it fits it. Others may leave
    this out, and then the engine can refuse a context that is too large only after its fit.
    """

    def least_nbytes(self, spec: ContextSpec) -> int:
        """At least so much will the context hold: a fit that would go beyond the memory for
        contexts is refused for it, so it must never be more than `Fitted.nbytes`. It should
        take no longer than some milliseconds."""
        ...
