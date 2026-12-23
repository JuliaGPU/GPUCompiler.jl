# Changes what a kernel of `Values` computes, and loads `Values`' extension.
module Extra
using Values
Values.value(::Int) = 222222
end
