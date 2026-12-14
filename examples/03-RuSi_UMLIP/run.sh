# we do optimization from different seed to have an ensemble uncertainty quantification
# that can be interpreted as a combination of MLIP prior with defined target data
for i in 1 2 3 4 5 6 7 8 9 10
do
eqopt-calphad --config config.yaml initial.tdb training_equilibria.csv --output-dir seed_$i --seed $i
done