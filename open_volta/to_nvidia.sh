#!/bin/bash
# Give the TITAN V back to the stock nvidia.ko.
B=0000:0e:00.0
lsmod | grep -q "^nouveau" && sudo rmmod nouveau
[ -z "$(readlink /sys/bus/pci/devices/$B/driver)" ] && sudo sh -c "echo $B > /sys/bus/pci/drivers/nvidia/bind"
sleep 3; sudo systemctl start nvidia-persistenced
echo "0e:00.0 -> $(basename "$(readlink /sys/bus/pci/devices/$B/driver)")"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
