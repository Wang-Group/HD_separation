# Chinese Path Reference

This file documents repository paths whose names contain Chinese characters.

- No files or folders are renamed here.
- The translations below are short working translations for readability.
- `wx` is kept as-is because it looks like an internal project/platform prefix rather than a Chinese word.

| Path | Type | Chinese text | Short translation | Comment |
|---|---|---|---|---|
| `EC_tool_sys/manager/robotic_arm/MG400/wx_八通道电解池` | directory | `八通道电解池` | `eight-channel electrolytic cell` | MG400 robot project folder containing position/config files for the eight-channel cell setup. |
| `EC_tool_sys/manager/robotic_arm/MG400/wx_电极片推送及旋转机构` | directory | `电极片推送及旋转机构` | `electrode-sheet pushing and rotating mechanism` | MG400 robot project folder for a mechanism that pushes and rotates electrode pieces. |
| `EC_tool_sys/manager/robotic_arm/MG400/wx-8channel取出电极片` | directory | `取出电极片` | `remove electrode sheet` | MG400 robot project folder for taking electrode pieces out of the 8-channel setup. |
| `EC_tool_sys/botorch_test/test/EC_HD/GP_test/异常序号.txt` | file | `异常序号` | `abnormal indices` | Text note listing problematic or outlier sample indices for the `GP_test` experiment area. |
| `EC_tool_sys/botorch_test/test/EC_HD/.ipynb_checkpoints/异常序号-checkpoint.txt` | file | `异常序号` | `abnormal indices` | Jupyter checkpoint copy of the same note file above. |

## Notes

- The three `MG400` directories appear to be robot-program/workcell folders with files such as `point.json`, `src0.lua`, and `scratch.xml`.
- The `异常序号` files are likely lab/test bookkeeping files rather than runtime code assets.
