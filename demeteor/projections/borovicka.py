import numpy as np
from typing import Union
from numpy.typing import ArrayLike

from .base import normalise_angles, Projection
from .shifters import TiltShifter
from .transformers import BiexponentialTransformer
from .zenith import ZenithShifter


class BorovickaProjection(Projection):
    """
    Borovička all-sky projection.
    """
    bounds = np.array((
        (None, None),  # x0
        (None, None),  # y0
        (None, None),  # a0
        (-1, 1),       # A -- TiltShifter's own range: the radius it divides by is 1 + A sin(...)
        (None, None),  # F
        (0.001, None), # V
        (None, None),  # S
        (None, None),  # D
        (None, None),  # P
        (None, None),  # Q
        (None, None),  # epsilon -- unbounded on purpose, see normalised()
        (None, None),  # E
    ))
    name = 'Borovička'

    def __init__(self,
                 x0: float = 0, y0: float = 0, a0: float = 0,
                 A: float = 0, F: float = 0,
                 V: float = 1, S: float = 0, D: float = 0, P: float = 0, Q: float = 0,
                 epsilon: float = 0, E: float = 0):
        super().__init__()
        self.axis_shifter = TiltShifter(x0=x0, y0=y0, a0=a0, A=A, F=F, E=E)
        self.radial_transform = BiexponentialTransformer(V, S, D, P, Q)
        self.zenith_shifter = ZenithShifter(epsilon=epsilon, E=E)

    def __call__(self,
                 x: Union[float, ArrayLike],
                 y: Union[float, ArrayLike]) -> tuple[np.ndarray, np.ndarray]:
        r, b = self.axis_shifter(x, y)
        u = self.radial_transform(r)
        z, a = self.zenith_shifter(u, b)
        return z, a

    def invert(self,
               z: ArrayLike,
               a: ArrayLike) -> tuple[ArrayLike, ArrayLike]:
        if z.shape == (0,):
            return np.empty((0,)), np.empty((0,))

        u, b = self.zenith_shifter.invert(z, a)
        r = self.radial_transform.invert(u)
        x, y = self.axis_shifter.invert(r, b)
        return x, y

    def __str__(self):
        return f"Borovička projection with \n" \
               f"   {self.axis_shifter} \n" \
               f"   {self.radial_transform} \n" \
               f"   {self.zenith_shifter}"

    def as_dict(self):
        return self.axis_shifter.as_dict() | self.radial_transform.as_dict() | self.zenith_shifter.as_dict()

    def as_tuple(self) -> tuple[float, ...]:
        return (
            self.axis_shifter.x0, self.axis_shifter.y0, self.axis_shifter.a0,
            self.axis_shifter.A, self.axis_shifter.F,
            self.radial_transform.V, self.radial_transform.S, self.radial_transform.D,
            self.radial_transform.P, self.radial_transform.Q,
            self.zenith_shifter.epsilon, self.zenith_shifter.E,
        )

    def normalised(self) -> 'BorovickaProjection':
        """
        The same projection with its angles wrapped into range. See base.normalise_angles.

        Unpacked by name rather than by index: this class and its neighbours happen to carry their
        angles at the same positions of as_tuple(), and relying on that is how a parameter ends up
        read from the wrong slot.
        """
        x0, y0, a0, A, F, V, S, D, P, Q, epsilon, E = self.as_tuple()
        a0, F, epsilon, E = normalise_angles(a0, F, epsilon, E)
        return BorovickaProjection(x0, y0, a0, A, F, V, S, D, P, Q, epsilon, E)

    @classmethod
    def from_dotmap(cls, dm):
        return cls(
            dm.x0, dm.y0, dm.a0,
            dm.A, dm.F,
            dm.V, dm.S, dm.D, dm.P, dm.Q,
            dm.epsilon, dm.E,
        )
