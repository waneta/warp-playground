# 04_physics Web 渲染器

## 文件

| 文件 | 说明 |
|------|------|
| `collision_viewer.html` | 20 球碰撞 + 冲量响应 |
| `rigid_body_viewer.html` | 16 方块刚体 + 四元数姿态 |
| `export_*.py` | 导出 Warp 仿真帧数据为 JSON |
| `_*.json` | 预计算的帧数据（内嵌在 HTML 中） |

## 重新生成数据

```bash
python 04_physics/web/export_collision.py
python 04_physics/web/export_rigid_body.py
```

## 使用

浏览器直接打开 `*_viewer.html`，无需服务器。
数据已内嵌在 HTML 中，`file://` 协议即可播放。
