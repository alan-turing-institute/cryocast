# Installation

## Prerequisites

Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/). CryoCast uses `uv` to manage the Python environment.

!!! note
    On an HPC system, `uv` installs to `~/.local/bin`. Make sure that your home directory has sufficient free space.

## Install CryoCast

??? warning "Isambard-AI: install `udunits` first"
    Isambard-AI uses ARM processors. There is no `aarch64` wheel for `cf-units`, so `uv` must build it. This build needs `udunits`.

    The CryoCast team has compiled `udunits` on Isambard-AI. To use it, set these environment variables:

    ```bash
    export UDUNITS2_XML_PATH=/projects/public/u6iz/shared/udunits/share/udunits/udunits2.xml
    export UDUNITS2_INCDIR=/projects/public/u6iz/shared/udunits/include/
    export UDUNITS2_LIBDIR=/projects/public/u6iz/shared/udunits/lib/
    ```

    Alternatively, compile `udunits` yourself:

    ```bash
    mkdir -p $HOME/software/src
    cd $HOME/software/src

    curl -L -o udunits-2.2.28.tar.gz https://downloads.unidata.ucar.edu/udunits/2.2.28/udunits-2.2.28.tar.gz
    tar -xzf udunits-2.2.28.tar.gz
    cd udunits-2.2.28

    ./configure --prefix=$HOME/software/udunits-2.2.28
    make -j4
    make install

    export UDUNITS2_XML_PATH=$HOME/software/udunits-2.2.28/share/udunits/udunits2.xml
    export UDUNITS2_INCDIR=$HOME/software/udunits-2.2.28/include
    export UDUNITS2_LIBDIR=$HOME/software/udunits-2.2.28/lib
    ```

Clone the repository and install CryoCast with `uv`:

```bash
git clone git@github.com:alan-turing-institute/cryocast.git
cd cryocast
uv sync --managed-python
```

Make sure that the `cryocast` command works:

```bash
uv run cryocast --help
```

Next, make a local config file. Refer to [Configuration](configuration.md).
