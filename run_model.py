#!/usr/bin/env python3
"""
Simple launcher for SEIRS-Environment model.
Choose between basic simulation and interactive GUI.
"""
import sys
import subprocess
from pathlib import Path

def main():
    print("SEIRS-Environment Model Launcher")
    print("=" * 40)
    print("1) Run basic simulation with plots")
    print("2) Launch interactive GUI")
    print("3) Run tests")
    print("4) Exit")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        print("Starting basic simulation...")
        subprocess.run([sys.executable, "src/simulate.py"])
    elif choice == "2":
        print("Launching interactive GUI...")
        subprocess.run([sys.executable, "src/interactive_model.py"])
    elif choice == "3":
        print("Running tests...")
        subprocess.run([sys.executable, "tests/tests.py"])
    elif choice == "4":
        print("Goodbye!")
    else:
        print("Invalid choice. Try again.")
        main()

if __name__ == "__main__":
    main()
