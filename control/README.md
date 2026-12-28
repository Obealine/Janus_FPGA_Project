# C++ control layer

`tvgen/` follows GPLPU's existing operator hierarchy.

```text
tvgen/
├─ app/
├─ iq/
└─ op/
   ├─ common/
   ├─ janus_rmsnorm/
   ├─ janus_rope/
   ├─ janus_cfg/
   ├─ janus_attention/
   ├─ janus_kv_cache/
   └─ janus_gen_head/
```

Each operator implements `OpBase`, IQ schedule generation, golden calculation,
input serialization and random request generation.

Build command in a C++17 environment:

```powershell
make -C .\control\tvgen
```

Generation-head and attention phase markers use reserved IQ IDs from 94 upward.
Map these IDs in the final SMI decoder before board deployment.
