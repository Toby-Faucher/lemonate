# fastchess, pinned. Build on bawn with:  nix-build bench/fastchess.nix   (sprt.py does it for you)
# The tag and hash below are the pin; nixpkgs only supplies the compiler and make.
{ pkgs ? import <nixpkgs> { } }:
pkgs.fastchess.overrideAttrs (old: rec {
  version = "1.8.3-alpha";
  src = pkgs.fetchFromGitHub {
    owner = "Disservin";
    repo = "fastchess";
    tag = "v${version}";
    hash = "sha256-eFUda+N+3tCYdtNMBRn4+zF6KqiAm46FKc68IfRe/9g=";
  };
})
