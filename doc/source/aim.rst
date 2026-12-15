=================================
Using AIM for Experiment Tracking
=================================

Our :class:`~rl_blox.logging.logger.AIMLogger` use
`AIM <https://aimstack.readthedocs.io/en/latest/index.html>`_ to track
experiments.

AIM is not part of rl-blox's optional dependencies: it has no release since
May 2025, it can only be installed with Python 3.12 or older, and its UI has
unfixed security advisories
(`GHSA-gmvv-rj92-9w35 <https://github.com/advisories/GHSA-gmvv-rj92-9w35>`_,
`GHSA-gp5h-f9c5-8355 <https://github.com/advisories/GHSA-gp5h-f9c5-8355>`_).
Install it with

.. code-block:: bash

    pip install aim

You can start the AIM UI with

.. code-block:: bash

    aim up

and analyze the results in any browser. An example is displayed below.

.. figure:: _static/aim.png
   :alt: AIM UI
   :align: center
   :width: 100%

   Example of visualization with AIM UI. In this case we tracked 20 runs of
   TD3 with the Pendulum-v1 environment and aggregated the metrics over runs.
