#!/bin/bash
# Move the TITAN V (0e:00.0) from nvidia.ko to nouveau, with a bus reset so nouveau cold-POSTs it.
B=0000:0e:00.0
sudo systemctl stop nvidia-persistenced
[ "$(basename "$(readlink /sys/bus/pci/devices/$B/driver)")" = nvidia ] && timeout 30 sudo sh -c "echo $B > /sys/bus/pci/drivers/nvidia/unbind"
[ -e /sys/bus/pci/devices/0000:0e:00.1 ] && sudo sh -c "echo 1 > /sys/bus/pci/devices/0000:0e:00.1/remove"
sudo sh -c "echo 1 > /sys/bus/pci/devices/$B/reset"; sleep 2
sudo modprobe -C /mnt/gputron/nvdriver-test/emptymodprobe nouveau; sleep 5
echo "0e:00.0 -> $(basename "$(readlink /sys/bus/pci/devices/$B/driver)")"
