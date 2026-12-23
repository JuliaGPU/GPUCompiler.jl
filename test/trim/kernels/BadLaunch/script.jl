# A program whose script adds a method to a function that a package's kernel calls. The
# kernel is compiled in a process without the script, so the build must fail.
using Values

Values.value(::Int) = 999999

function (@main)(args)
    println(Core.stdout, sizeof(Values.values_image().code))
    return 0
end
