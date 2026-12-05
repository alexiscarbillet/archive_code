module github.com/username/myproject

go 1.20

require (
	// Web framework
	github.com/gin-gonic/gin v1.9.0

	// HTTP client helpers
	github.com/go-resty/resty/v2 v2.7.0

	// Mocking utility for testing
	github.com/golang/mock v1.6.0

	// ORM (Object-Relational Mapping) for databases
	github.com/jinzhu/gorm v1.9.16

	// Database driver for PostgreSQL (used with GORM)
	github.com/lib/pq v1.10.4

	// Logging library
	github.com/sirupsen/logrus v1.9.0

	// Unit testing utilities
	github.com/stretchr/testify v1.8.1

	// Go context package
	golang.org/x/net v0.11.0
)
