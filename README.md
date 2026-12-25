# reformulated-dynamic-relaxations

This repository illustrates a new lower-bounding method for dynamic global optimization, detailed in a submitted manuscript by Chui and Khan. This method computes a new lower bound $J^L$ for the optimal value of the optimization problem:

$$
\min_{\mathbf{p}\in P} g(\mathbf{p},\mathbf{x}(t_f,\mathbf{p})),
$$

where $P\subset\mathbb{R}^m$ is an interval, and $\mathbf{x}$ solves the parametric ordinary differential equation:

$$
\dot{\mathbf{x}} = \mathbf{f}(t,\mathbf{p},\mathbf{x}),
\qquad \mathbf{x}(t_0,\mathbf{p}) = \mathbf{x}_0(\mathbf{p}).
$$

This new method applies [Tsoukalas and Mitsos's convex relaxation rule](https://doi.org/10.1016/j.dche.2023.100097) for composite functions in a new way, using any continuous convex relaxation $g^{cv}$ of the cost function $g$, and any state relaxations $\mathbf{x}^{cv/cc}$ of the ODE solution $\mathbf{x}$:

$$
J^L := \min_{\mathbf{p}\in P, \mathbf{y}\in\mathbb{R}^n} g^{cv}(\mathbf{p},\mathbf{y}),
\qquad\text{subject to:}\qquad
\mathbf{x}^{cv}(t_f,\mathbf{p})
\leq \mathbf{y}
\leq \mathbf{x}^{cc}(t_f,\mathbf{p}).
$$

This implementation was developed by Steven Chui in Julia. This repository is tied to the accompanying article, and will not be updated except for bug fixes. This work was supported by the
Natural Sciences and Engineering Research Council of Canada (NSERC) under Grant RGPIN-2017-05944.

## Examples

Code is included for three numerical instances of the above problem:

* [Example 1](examples/example1/Example1.jl)
* [Example 2](examples/example2/Example2.jl)
* [Example 3](examples/example3/Example3.jl)

## Dependencies

The new lower bounding method was implemented in Julia v1.11.7
with the following packages:

* EAGO.jl v0.8.3
* Ipopt.jl v1.13.10
* JuMP.jl v1.29.3
* MathOptInterface.jl v1.46.0
* McCormick.jl v0.13.11
* DifferentialEquations.jl v7.16.1
* SciMLSensitivity v7.91.0
* Plots.jl v1.41.6
* PythonPlot.jl v1.0.6
* DelimitedFiles.jl v1.9.1
