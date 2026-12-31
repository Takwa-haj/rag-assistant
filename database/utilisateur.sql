-- Utilisateur en lecture seule. Mot de passe identique à MYSQL_PASSWORD dans .env
CREATE USER IF NOT EXISTS 'rag_lecture'@'localhost' IDENTIFIED BY 'changez_moi';
GRANT SELECT ON rag_agentic.* TO 'rag_lecture'@'localhost';
FLUSH PRIVILEGES;
