NASA CEA v3.3.4 - Chemical Equilibrium with Applications
=========================================================

This folder contains the unmodified Windows x64 command line build of NASA CEA
v3.3.4 as published by NASA at https://github.com/nasa/cea/releases/tag/v3.3.4:

  cea.exe     <- cea-cli-windows-amd64-gfortran__source__cea.exe
                 SHA-256 012f90ee625136723edf3a3d4cd92b4e59666bf176cc73910f7417a8780e1910
  thermo.lib  <- cea-cli-windows-amd64-gfortran__thermo.lib
                 SHA-256 93ae62dbe49108a4d88992442c55a2d66587eb8813fb39430be3f2bdb5651116
  trans.lib   <- cea-cli-windows-amd64-gfortran__trans.lib
                 SHA-256 c203d9330746405e1b57008cd697354745ab991694b4ca11ed556b18cb834111

The files were only renamed. NASA CEA is Copyright (c) 2025, United States
Government as represented by the Administrator of the National Aeronautics and
Space Administration, and licensed under the Apache License, Version 2.0
(see LICENSE.txt and NOTICE.txt in this folder). LEAT itself is licensed
separately (see LICENSE.txt in the LEAT root folder).

Linux and macOS: run "python scripts/get_cea.py" from the LEAT folder. It
downloads the matching build of the same release into this folder (on ARM
platforms this replaces thermo.lib with the ARM build of the release).
