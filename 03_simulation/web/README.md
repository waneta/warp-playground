# 03_simulation Web 渲染器

## 文件

| 文件 | 说明 |
|------|------|
| `particles_viewer.html` | 200 粒子下落弹跳动画 |
| `gravity_viewer.html` | 64 天体 N 体引力轨道 |
| `cloth_viewer.html` | 10×10 布料网格下垂 |
| `export_*.py` | 导出 Warp 仿真帧数据为 JSON |
| `_*.json` | 预计算的帧数据（内嵌在 HTML 中） |

## 重新生成数据

修改仿真参数后，重新导出：

```bash
python 03_simulation/web/export_particles.py
python 03_simulation/web/export_gravity.py
python 03_simulation/web/export_cloth.py
```

## 使用

浏览器直接打开 `*_viewer.html`，无需服务器。
数据已内嵌在 HTML 中，`file://` 协议即可播放。
