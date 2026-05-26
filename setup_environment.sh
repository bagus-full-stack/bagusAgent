#!/bin/bash

# Vérification et installation de l'environnement virtuel
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi

# Activation de l'environnement virtuel
source venv/bin/activate

# Mise à jour de pip
pip install --upgrade pip

# Installation des dépendances
pip install -r requirements.txt

echo "L'environnement virtuel est prêt et pytest est installé."
