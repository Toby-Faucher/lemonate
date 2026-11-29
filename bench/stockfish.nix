# Stockfish 15.1, pinned: the anchor engine for bench/elo.py. Its UCI_Elo levels define the scale every
# rating in bench/elo.jsonl is on, so the version must not drift. Build on bawn with:
#   nix-build bench/stockfish.nix      (elo.py does it for you)
# The tag, the net and their hashes are the pin; nixpkgs only supplies the compiler and make.
{ pkgs ? import <nixpkgs> { } }:
let
  net = pkgs.fetchurl {
    url = "https://tests.stockfishchess.org/api/nn/nn-ad9b42354671.nnue";
    sha256 = "11mpdhnsfggldgvmzwmya64pp3fndyppi2fkdf8kfhbi8qsl56xd";
  };
in
pkgs.stdenv.mkDerivation {
  pname = "stockfish";
  version = "15.1";
  src = pkgs.fetchFromGitHub {
    owner = "official-stockfish";
    repo = "Stockfish";
    rev = "sf_15.1";
    sha256 = "0zmnv8vbhhid73pjyxg56r4ckm887znv4d55br370plm3p5b56xa";
  };
  # The Makefile's `net` step insists on curl or wget even when the net is present, and the build has no
  # network: this `curl` only ever answers with the pinned net, which the Makefile then checks by hash.
  nativeBuildInputs = [
    (pkgs.writeShellScriptBin "curl" "cat ${net}")
  ];
  postUnpack = "cp ${net} $sourceRoot/src/nn-ad9b42354671.nnue";
  buildPhase = "make -C src -j4 build ARCH=x86-64-avx2 COMP=gcc";
  installPhase = "install -Dm755 src/stockfish $out/bin/stockfish";
}
