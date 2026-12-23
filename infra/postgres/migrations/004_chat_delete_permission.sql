-- Разрешаем backend удалять только сессии чата; сообщения удаляются каскадно.
SELECT format('GRANT DELETE ON TABLE app.ai_chat_sessions TO %I', :'backend_user')
\gexec
