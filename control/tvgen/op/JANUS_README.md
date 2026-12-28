# Standalone Janus OpBase layer

The six `janus_*` directories are copied with their shared `OpBase` contract
and minimal `app`/`iq` headers. The source tree can be built independently of
the parent GPLPU checkout with the Makefile in `../`.

The generated IQ streams use GPLPU's 41-bit scheduling header and existing UR,
RtoVR, FPMUL, FPADD and adder-tree IDs. Generation-head and attention phase
markers use reserved IDs from 94 upward and must be mapped in the final SMI
decoder before board deployment.
