#!/bin/bash
# One-time setup of the cloud VM (Ubuntu 22.04/24.04, e.g. AWS EC2 t3.medium, 30 GB disk).
# Installs Docker, Java, Jenkins, git and python venv; gives Jenkins access to Docker; adds 2 GB swap.
# Run as the default sudo user:   bash vm_setup.sh
set -eo pipefail

sudo apt-get update
sudo apt-get install -y docker.io git curl python3 python3-venv python3-pip fontconfig
sudo apt-get install -y openjdk-21-jre || sudo apt-get install -y openjdk-17-jre   # Jenkins needs Java 17 or 21

# Jenkins LTS from the official apt repo (if apt rejects the signature, use the key named on
# https://www.jenkins.io/doc/book/installing/linux/ )
sudo mkdir -p /etc/apt/keyrings
sudo curl -fsSL -o /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list > /dev/null
sudo apt-get update
sudo apt-get install -y jenkins

# the jenkins user runs docker build / push / run
sudo usermod -aG docker jenkins
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker
sudo systemctl restart jenkins

# swap helps docker build (torch) on a 4 GB machine
if ! swapon --show | grep -q swapfile; then
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab > /dev/null
fi

echo
echo "Jenkins initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword
