# plot-saturated-mixing-ratio.plt

# produce graph with following command:
#    gnuplot -e "load 'plot-saturated-mixing-ratio.plt'"

reset
set terminal pngcairo enhanced font "Arial,16" size 800,600
set output "saturated-mixing-ratio-graph.png"

set xlabel "Temperature"
set ylabel "Pressure"
set zlabel "Saturated Mixing Ratio" rotate by 90

set dgrid3d 50,50 spline
set hidden3d

splot \
  "saturated-mixing-ratio-main.dat"   using 1:2:3 with lines lw 2 lc rgb "forest-green" title "Reference model outputs", \
  "saturated-mixing-ratio-enzyme.dat" using 1:2:4 with lines lw 2 lc rgb "skyblue"      title "Enzyme-based model outputs"

unset output
