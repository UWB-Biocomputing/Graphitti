# 1.3 Quickstart

## 1.3.1 Quick Sanity Test

As a quick start and sanity test, let's run a small, prepackaged simulation to make sure everything is good to go. 

1. In a terminal window, navigate to the main project folder

   ```shell
   $ cd YOUR_PATH_TO_GRAPHITTI/Graphitti/build
   ```

2. Compile the executable.
   ```shell
   $ cmake ..
   $ make
   $ ./tests
   ```
   To compile the GPU version, use the cmake conditional flag ENABLE_CUDA, setting it to YES
   ```shell
   cmake -D ENABLE_CUDA=YES ..
   ```

   By default, the target CUDA architecture is `native`, which compiles for the GPU(s) installed in the build machine.
   To target a different architecture, or to build on a machine without a GPU, use the cmake conditional flag TARGET_ARCH, setting it to the GPU's compute capability without the dot (for example, 7.0 becomes 70):
   ```shell
   cmake -D ENABLE_CUDA=YES -D TARGET_ARCH=70 ..
   ```
   To find a GPU's compute capability, run `nvidia-smi --query-gpu=name,compute_cap --format=csv`.
3. Unless you have the necessary **HDF5** libraries installed please only use XML recorders only.

   - HDF5 is useful for making the data analysis easier for Matlab, which has native HDF5 support, after a simulation - especially a very long one; but it is fine to use the default XML output.
   - If you like to use HDF5 or have issues with using HDF5, see [Using Graphitti with HDF5](https://github.com/UWB-Biocomputing/BrainGrid/wiki/Using-BrainGrid-with-HDF5)

   **!!!** Note: Make sure your output file extension in the configuration file (under Graphitti/configfiles/) matches your choice of *Recorder*. Otherwise an error will be thrown upon compilation. 

   For example, if you are using HDF5, the output file extension should be **.h5** instead of **.xml**. 

   ```xml
   <OutputParams name="OutputParams">
     <stateOutputFileName name="stateOutputFileName">results/static_izh_historyDump.h5
     </stateOutputFileName>
   </OutputParams>
   ```

   The details of configuration file will be discussed in the next section [1.4 Configuration](configuration.md).


4. Run it with one of our numerous test files 

   ```shell
   $ ./cgraphitti -c <path to config file>
   ```

   ```shell
   $ ./cgraphitti -c ../configfiles/test-small.xml
   ```

5. To access the command line options of Graphitti, use the `-help` flag with its CPU or GPU executable. Here's an example of how to run it:

    ```
    $ ./cgraphitti -help
    ```

The following options are available:

- `-c, --configfile=<configfile>`: Specifies the filepath for the parameter configuration file. This file is required.
- `-i, --inputfile=<stimulusfile>`: Specifies the filepath for the stimulus input file. This file is required.
- `-d, --deserializefile=<deserializefile>`: Specifies the filepath for simulation deserialization. Enabling this option allows you to deserialize a previous simulation.
- `-s, --serializefile=<serializefile>`: Specifies the filepath for simulation serialization. Enabling this option allows you to serialize the simulation.
- `-g, --device=<GPU device ID>`: Specifies the ID of the GPU device to be used. Available only when the
high-performance GPU version has been compiled (`ggraphitti`).
- `-v, --version`: Outputs the current git commit ID and exits.


6. The program will then run and display the current step and epoch of the simulation. The output of the simulation (after the end of the simulation) will be saved in the ```Output/Results``` folder.

The run time of this test is small-ish on a fast computer (maybe a couple minutes), but this particular test also doesn't do much. The output will be mostly nothing - but it shouldn't crash or give you anything weird. 

If you want to run a real test, you could use test-small-connected.xml, but be noted that using the single threaded version of this (or any larger test) will result in hours of waiting, but the output will be much more interesting. You can take a look at the next section on **Screen** for how to deal with these wait times.

## 1.3.2 Use of Screen 

When you run a simulation with Graphitti, you may not want to wait around for it to run to completion. This is especially true if running it remotely. To help with this, you can use the built in `screen` command in Linux.

The `screen` command will essentially allow you to start a simulation and then detach it so that it runs in the background.  This has the huge advantage of allowing you to log out of the server you are remotely connected to.  Here is how:

1. Before running the simulation, start a screen by typing:

   ````shell
   $ screen
   ````

2. Start the Simulation

   ```shell
   $ ./cgraphitti -c ../configfiles/test-small.xml
   ```

3. Detach the screen by pressing the following key combinations:
   `"Ctrl+A"`  then `"Ctrl+D"`

4. Allow the simulation to run as long as you want. During this time, you can log out without any problem.

5. Reattach the screen whenever you want to check in on it.

   ```shell
   $ screen -r
   ```

6. If it isn't done yet, detach again and come back later.


-------------
[>> Next: 1.4 Configuration](configuration.md)

-------------
[<< Go back to User Documentation page](index.md)

-------------
[<< Go back to Graphitti home page](http://uwb-biocomputing.github.io/Graphitti/)
