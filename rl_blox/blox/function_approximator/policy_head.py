import gymnasium as gym
import jax.numpy as jnp
import tensorflow_probability.substrates.jax.bijectors as tfb
import tensorflow_probability.substrates.jax.distributions as dist
from flax import nnx


class DeterministicTanhPolicy(nnx.Module):
    r"""Policy with tanh scaling for continuous action spaces.

    The deterministic policy directly maps observations to actions, hence,
    represents the function :math:`\pi(o) = a`.

    The output of the underlying function approximator is scaled with tanh
    to [-1, 1] and then scaled to [action_space.low, action_space.high].

    Parameters
    ----------
    net : nnx.Module
        Neural network that maps observations to unscaled actions.
    """

    policy_net: nnx.Module
    """Underlying function approximator."""

    action_scale: nnx.Variable[jnp.ndarray]
    """Scales for each component of the action."""

    action_bias: nnx.Variable[jnp.ndarray]
    """Offset for each component of the action."""

    def __init__(self, policy_net: nnx.Module, action_space: gym.spaces.Box):
        self.policy_net = policy_net
        self.action_scale = nnx.Variable(
            jnp.array((action_space.high - action_space.low) / 2.0)
        )
        self.action_bias = nnx.Variable(
            jnp.array((action_space.high + action_space.low) / 2.0)
        )

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        y = self.policy_net(observation)
        return self.scale_output(y)

    def scale_output(self, y: jnp.ndarray) -> jnp.ndarray:
        return nnx.tanh(y) * jnp.broadcast_to(
            self.action_scale.value, y.shape
        ) + jnp.broadcast_to(self.action_bias.value, y.shape)


class StochasticPolicyBase(nnx.Module):
    """Base class for probabilistic policies.

    A subclass must define the functions

    * :func:`~StochasticPolicyBase.__call__`
    * :func:`~StochasticPolicyBase.sample`
    * :func:`~StochasticPolicyBase.log_probability`
    * :func:`~StochasticPolicyBase.entropy`
    """

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Compute action probabilities for given observation."""
        raise NotImplementedError("Subclasses must implement __call__ method.")

    def sample(self, observation: jnp.ndarray, key: jnp.ndarray) -> jnp.ndarray:
        """Sample action from policy given observation.

        Parameters
        ----------
        observation : array
            Observation.

        key : array
            Pseudo random number generator key for sampling.

        Returns
        -------
        action : array
            Sampled action.
        """
        raise NotImplementedError("Subclasses must implement sample method.")

    def log_probability(
        self,
        observation: jnp.ndarray,
        action: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute log probability of action given observation.

        Parameters
        ----------
        observation : array
            Observation.

        action : array
            Action.

        Returns
        -------
        log_prob : array
            Log probability of action given observation.
        """
        raise NotImplementedError(
            "Subclasses must implement log_probability method."
        )

    def entropy(self, observation: jnp.ndarray) -> jnp.ndarray:
        """Compute entropy of policy for given observation.

        Parameters
        ----------
        observation : array
            Observation.

        Returns
        -------
        entropy : array, shape (n_samples,)
            Entropy of policy for given observations.
        """
        raise NotImplementedError("Subclasses must implement entropy method.")


class GaussianTanhPolicy(StochasticPolicyBase):
    r"""Gaussian policy with tanh squashing for continuous action spaces.

    The policy samples :math:`u` from a Gaussian distribution, whose mean and
    log variance the underlying function approximator predicts, and squashes
    it to the action :math:`a = \tanh(u) \cdot s + b`, where the scale
    :math:`s` and the offset :math:`b` map [-1, 1] to
    [action_space.low, action_space.high]. All methods use this distribution.
    Log probabilities include the change of variables of the squashing.

    Parameters
    ----------
    policy_net : nnx.Module
        Gaussian neural network that maps observations to the mean and log
        variance of :math:`u`.

    action_space : gym.spaces.Box
        Bounded action space.
    """

    net: nnx.Module
    """Underlying function approximator."""

    action_scale: nnx.Variable[jnp.ndarray]
    """Scales for each component of the action."""

    action_bias: nnx.Variable[jnp.ndarray]
    """Offset for each component of the action."""

    def __init__(self, policy_net: nnx.Module, action_space: gym.spaces.Box):
        self.net = policy_net
        self.action_scale = nnx.Variable(
            jnp.array((action_space.high - action_space.low) / 2.0)
        )
        self.action_bias = nnx.Variable(
            jnp.array((action_space.high + action_space.low) / 2.0)
        )

    def __call__(
        self, observation: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Compute the squashed mean and the standard deviation of :math:`u`.

        Parameters
        ----------
        observation : array
            Observation.

        Returns
        -------
        action : array
            Squashed mean of :math:`u`, the deterministic action.

        std : array
            Standard deviation of :math:`u`.
        """
        mean, std = self._mean_and_std(observation)
        return self._squash().forward(mean), std

    def _mean_and_std(
        self, observation: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        mean, log_var = self.net(observation)
        std = jnp.exp(jnp.clip(0.5 * log_var, -20.0, 2.0))
        return mean, std

    def _squash(self) -> tfb.Bijector:
        return tfb.Chain(
            [
                tfb.Shift(self.action_bias.value),
                tfb.Scale(self.action_scale.value),
                tfb.Tanh(),
            ]
        )

    def _distribution(
        self, observation: jnp.ndarray
    ) -> dist.TransformedDistribution:
        mean, std = self._mean_and_std(observation)
        return dist.TransformedDistribution(
            dist.MultivariateNormalDiag(loc=mean, scale_diag=std),
            self._squash(),
        )

    @nnx.jit
    def sample(self, observation: jnp.ndarray, key: jnp.ndarray) -> jnp.ndarray:
        """Sample action from the squashed Gaussian distribution."""
        return self._distribution(observation).sample(seed=key)

    def log_probability(
        self,
        observation: jnp.ndarray,
        action: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute log probability of action given observation.

        The log probability at the bounds is minus infinity. To keep it finite,
        actions are clipped to the open interval between the bounds before the
        inverse of tanh.
        """
        mean, std = self._mean_and_std(observation)
        y = (action - self.action_bias.value) / self.action_scale.value
        eps = jnp.finfo(y.dtype).eps
        u = jnp.arctanh(jnp.clip(y, -1.0 + eps, 1.0 - eps))
        gaussian = dist.MultivariateNormalDiag(loc=mean, scale_diag=std)
        return gaussian.log_prob(u) - self._squash().forward_log_det_jacobian(
            u, event_ndims=1
        )

    def sample_and_log_prob(
        self, observation: jnp.ndarray, key: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Sample action and compute its log probability.

        The log probability is computed from :math:`u` and not from the
        action, so it stays accurate when tanh saturates.

        Parameters
        ----------
        observation : array
            Observation.

        key : array
            Pseudo random number generator key for sampling.

        Returns
        -------
        action : array
            Sampled action.

        log_prob : array
            Log probability of the sampled action given observation.
        """
        return self._distribution(observation).experimental_sample_and_log_prob(
            seed=key
        )

    def entropy(self, observations: jnp.ndarray) -> jnp.ndarray:
        """Not implemented, because the entropy has no closed form.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "The entropy of a tanh-squashed Gaussian has no closed form."
        )


class GaussianPolicy(StochasticPolicyBase):
    """Gaussian policy for continuous action spaces.

    Wraps a Gaussian neural network that maps observations to a Gaussian
    distribution over actions, i.e., mean vector and log variance vector.

    Parameters
    ----------
    net : nnx.Module
        Gaussian neural network that maps observations to mean and log variance.
    """

    net: nnx.Module

    def __init__(self, net: nnx.Module):
        self.net = net

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        return self.net(observation)[0]

    @nnx.jit
    def sample(self, observation: jnp.ndarray, key: jnp.ndarray) -> jnp.ndarray:
        """Sample action from Gaussian distribution."""
        mean, log_var = self.net(observation)
        log_std = jnp.clip(0.5 * log_var, -20.0, 2.0)
        std = jnp.exp(log_std)
        # same as
        # jax.random.normal(key, mean.shape)
        # * jnp.exp(jnp.clip(0.5 * log_var, -20.0, 2.0))
        # + mean
        return dist.MultivariateNormalDiag(loc=mean, scale_diag=std).sample(
            seed=key,
            sample_shape=(),
        )

    def log_probability(
        self,
        observation: jnp.ndarray,
        action: jnp.ndarray,
    ) -> jnp.ndarray:
        """Compute log probability of action given observation."""
        mean, log_var = self.net(observation)
        log_std = jnp.clip(0.5 * log_var, -20.0, 2.0)
        std = jnp.exp(log_std)
        # same as
        # -jnp.log(std)
        # - 0.5 * jnp.log(2.0 * jnp.pi)
        # - 0.5 * ((action - mean) / std) ** 2
        return dist.MultivariateNormalDiag(loc=mean, scale_diag=std).log_prob(
            action
        )

    def entropy(self, observations: jnp.ndarray) -> jnp.ndarray:
        """Compute entropy of policy for given observation."""
        mean, log_var = self.net(observations)
        log_std = jnp.clip(0.5 * log_var, -20.0, 2.0)
        std = jnp.exp(log_std)
        return dist.MultivariateNormalDiag(loc=mean, scale_diag=std).entropy()


class SoftmaxPolicy(StochasticPolicyBase):
    r"""Softmax policy for discrete action spaces.

    Wraps a softmax neural network that maps observations to the logits of each
    action.

    Parameters
    ----------
    net : nnx.Module
        Neural network that maps observations to logits.
    """

    net: nnx.Module

    def __init__(self, net: nnx.Module):
        self.net = net

    def __call__(self, observation: jnp.ndarray) -> jnp.ndarray:
        return nnx.softmax(self.logits(observation))

    def logits(self, observation: jnp.ndarray) -> jnp.ndarray:
        return self.net(observation)

    @nnx.jit
    def sample(self, observation: jnp.ndarray, key: jnp.ndarray) -> jnp.ndarray:
        return dist.Categorical(logits=self.logits(observation)).sample(
            seed=key,
            sample_shape=(),
        )

    def log_probability(
        self, observation: jnp.ndarray, action: jnp.ndarray
    ) -> jnp.ndarray:
        return dist.Categorical(logits=self.logits(observation)).log_prob(
            action
        )

    def entropy(self, observations: jnp.ndarray) -> jnp.ndarray:
        """Compute entropy of policy for given observation."""
        logits = self.logits(observations)
        return dist.Categorical(logits=logits).entropy()
