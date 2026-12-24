# Freefall on OpenPersist

`freefall-openpersist-adapter.patch` adds OpenPersist to [Freefall](https://github.com/walidboulanouar/freefall) as a live provider, on top of its commit `9c4912d`. Freefall is MIT licensed, see [LICENSE](LICENSE).

```
git clone https://github.com/walidboulanouar/freefall && cd freefall
git checkout 9c4912d && git am ../freefall-openpersist-adapter.patch
```

It reads `OPENPERSIST_KEY` and `FREEFALL_OPENPERSIST_BASE_URL` (`https://.../v1`). The live provider is then `openpersist:gemma-4-12b`.
