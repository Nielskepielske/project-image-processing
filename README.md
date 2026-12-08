# README

## Bevindingen

Als we het sinogram fout draaien/transponeren krijgen we een soort image die er als volgt uitziet:
![wrong rot](img/wrong_sin_rot.png)

Terwijl deze er eerder als volgt hoort uit te zien:
![correct](img/correct_rot.png)

Dit hangt af van de rotatie waarin het sinogram zich orienteerd:

- Wij nemen p op de y-as en theta op de x-as, maar dit kan ook omgekeerd zijn (in dat geval zien we horizontale waves op het sinogram) en dan transponeren we dit even aangezien we dit omgekeerd verwerken.
