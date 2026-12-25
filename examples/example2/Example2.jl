#=
Example2.jl

To demonstrate usage of alphaBB relaxation
for g^{cv} in place of McCormick relaxations 


Applying Tsoukalas-Mitsos convex relaxation
in dynamic global optimization

Written by Steven Chui on 2026-02-17
=#

include("../../src/TsoukalasMitsos.jl")
include("ODERelaxationSubgradient-Ex2.jl")
include("alphaBBRelaxation.jl")



g(x,p) = p[1]*cos(x[2]/50) + p[1]*x[1] + x[2]

dgdx(x, p) = 
[
    p[1],
    1 - (p[1]/50)*sin(x[2]/50)
]

dgdp(x, p) = [cos(x[2]/50) + x[1]]


f(x,p,t) = 
[
    0.05*p[1]/5*(x[1] - p[1]*x[2] - 10),
    sin(p[1]*x[1]/20) - 0.05*p[1]*x[2]
]


x0(p) = [5.0, 3.5] .- 0.5*p[1]

pL = -5.0
pU = 10.0
tSpan = (0.0, 3.0)

prob = setup_dyn_optim_problem(g, dgdx, dgdp, f, x0, tSpan, pL, pU)


aBBV1Result = global_minimize_J(prob, JL_alphaBB_v1)
aBBV2Result = global_minimize_J(prob, JL_alphaBB_v2)
GMBResult = global_minimize_J(prob, JL_GMB)

#============================================================#
# CONVERGENCE PLOT
#============================================================#


fig = plot_global_lower_bounds_over_iterations(
    (aBBV1Result[end-1], aBBV2Result[end-1], GMBResult[end-1]),
    [L"J_1^L", L"J_2^L", L"J^{GMB,L}"],
    [:circle, :square, :diamond],
    [7, 7, 7],
    [:orange, :blue, :green]
)

savefig(fig, "examples/example2/ex2_convergence.png")


#============================================================#
# GENERATE RELAXATION DATA
#============================================================#

using DelimitedFiles

header = ['p' 'J' "J-GMB-CV" "J-GMB-L" "J-IAB-L" "J-aBB1-CV" "J-aBB1-L" "J-aBB2-CV" "J-aBB2-L"]
filePath = "examples/example2/ex2_relaxation_data.csv"
writedlm(filePath, header, ',')

nMesh = 200
pRange = range(prob.pL[1], prob.pU[1], length = nMesh)

JGMBL = JL_GMB(prob)[end]
JIABL = JL_IAB(prob)[end]
JaBB1L = JL_alphaBB_v1(prob)[end]
JaBB2L = JL_alphaBB_v2(prob)[end]

for p in pRange

    row = [p J_func(prob, [p]) JCV_GMB(prob, p) JGMBL JIABL JCV_alphaBB_v1(prob, [p])[end] JaBB1L JCV_alphaBB_v2(prob, [p])[end] JaBB2L]

    open(filePath, "a") do io
        writedlm(io, row, ',')
    end

end #for

#============================================================#
# PLOT RELAXATION
#============================================================#

using Plots, LaTeXStrings
pythonplot()


data = readdlm(filePath, ',', skipstart=1)

figR = plot(
    data[:,1],
    data[:,2:end],
    label=[L"J" L"J^{GMB,cv}" L"J^{GMB,L}" L"J^{IAB,L}" L"J^{cv}_1" L"J^{L}_1" L"J^{cv}_2" L"J^{L}_2"],
    c = [:black :green :green :red :orange :orange :blue :blue],
    ls = [:solid :solid :dash :dash :solid :dash :solid :dash],
    xlabel = L"p",
    ylabel = L"J"
)

savefig(figR, "examples/example2/ex2_relaxations.png")