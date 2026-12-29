# Batch build of the SPI demo image. Run from fpga/build/, after building the firmware:
#   make -C sdk spi_demo
#   gw_sh ../build_spi_demo.tcl
# The bitstream is impl/pnr/tangnano20k_spi_demo.fs.
set spi_demo 1
source ../build.tcl
