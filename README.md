# COBEM 2027 — Aerospike

Projeto para análise de um motor aerospike usando o método das características e CFD com OpenFOAM.

## Instalação

Os pacote python necessários para rodar os scripts estão salvos no requiments.txt. Para instalá-lo, utilize o comando:

```bash
python -m pip install -r requirements.txt
```

## Pastas

- `characteristics/`: cálculo das características, condições de contorno e figuras do método das características.
- `geometry/`: criação das geometrias do spike e geração das malhas.
- `openfoam/`: cálculo das condições do inlet e preparação da condição inicial para o OpenFOAM.

## Ordem de execução

Siga os passos a seguir caso queira explocar outra geometria ou condição ambiente.

Primeiro rode os arquivos do método das características:
1. `characteristics/scripts/01-characteristics.py`
2. `characteristics/scripts/02-boundary.py`
3. `characteristics/scripts/03-figures.py`

Crie a geometria e a malha dos casos que serão analisados:
1. `geometry/1-geometries.py`
2. `geometry/2-mesh.py`

Calcule qual é a condição no inlet:
1. `openfoam/inlet.py`

Se você for analisar a geometria com spike completo, rode o arquivo a seguir para gerar a condição inicial:
1. `openfoam/initialize.py`
