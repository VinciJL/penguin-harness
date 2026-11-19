# 统一 API 贡献层

- **日期：** 2026-11-19
- **类型：** feature
- **范围：** `core`、`server`、`docs`

[English](2026-11-19-unified-api-contributions.md)

模块与插件现在可以向一个统一的 API 层贡献端点。端点在贡献方的 manifest 里就是一条贡献——与其他槽相同的 `contributes` 条目加 `@Bind` 代码半——它的两个面各自携带一枚 `boolean | options` 形状的绑出声明：`true` 按默认形状绑出该面，`false` 不绑出，选项对象按声明的形状绑出（CLI 命令键加摘要，或 HTTP 路径、方法与摘要）。契约类型由 `@prismshadow/penguin-core/plugin` 出口。

本层通过一个路由组 `/api/apis` 服务它持有的端点：列表对任何登录用户开放，另有两个仅限管理员的调用面——`invoke` 调用一个端点的 HTTP 面，`run` 执行它的 CLI 面并应答退出码与输出。授权是本层自己的横切：它服务的任何端点都不是公开路径，任何既有路由组的闸也不放宽。按端点自定义授权留作单独决策。

`UnifiedApiModule` 接在平台树上插件 CLI 命令 provider 旁；既有插件 CLI 命令面与 HTTP 路由组的鉴权不变。
