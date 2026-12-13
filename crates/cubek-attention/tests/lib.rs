//! Every attention routine launched as a kernel, its output and the logsumexp it writes beside it
//! against a host reference computed in `f64`: a folder per kind of routine, laid out as the
//! routines are.

#![cfg(feature = "tiled")]

mod attention;
