@{
    schema = 1
    project = @{
        name = 'libllmcpu'
        type = 'cli'
        'default-target' = 'llmcpu'
    }
    dependencies = @{ owner = 'dd' }
    build = @{
        'x64-windows' = @{
            debug = 'debug'
            release = 'release'
        }
        'x64-linux' = @{
            debug = 'debug'
            release = 'release'
        }
    }
    targets = @(
        @{
            id = 'llmcpu'
            kind = 'cli'
            'cmake-target' = 'llmcpu'
            'test-label' = 'llmcpu'
            'debug-path' = 'exe/llmcpu-d{exe}'
            'release-path' = 'exe/llmcpu{exe}'
        }
    )
    commands = @{
        download = @{
            description = 'Download a GGUF weight file into ./models. No --name lists the known models. Network unless already present.'
            script = 'cmake/project-command.ps1'
            effects = 'write'
            'supports-dry-run' = $true
            'timeout-secs' = 7200
            parameters = @{
                name = @{ type = 'string'; description = "Model key, or 'all'. Omit to list the catalogue." }
            }
        }
    }
}
